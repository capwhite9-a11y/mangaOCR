package com.mangaocr.pack

import android.content.Context
import com.mangaocr.model.OcrScript
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject

private val digestPattern = Regex("[0-9a-fA-F]{64}")

data class ModelPackEntry(
    val id: String,
    val version: String,
    val fileName: String,
    val sha256: String,
    val sizeBytes: Long,
    val downloadUrl: String,
    val scripts: Set<OcrScript>
) {
    internal fun validate() {
        require(id.isNotBlank() && version.isNotBlank() && scripts.isNotEmpty())
        require(fileName.matches(Regex("[A-Za-z0-9_-][A-Za-z0-9_.-]*")) && !fileName.endsWith('.'))
        require(sizeBytes > 0 && digestPattern.matches(sha256))
    }

    internal fun json(): JSONObject = JSONObject()
        .put("id", id).put("version", version).put("fileName", fileName)
        .put("sha256", sha256).put("sizeBytes", sizeBytes).put("downloadUrl", downloadUrl)
        .put("scripts", JSONArray(scripts.map { it.name }.sorted()))

    companion object {
        fun fromJson(obj: JSONObject): ModelPackEntry {
            val names = obj.getJSONArray("scripts")
            return ModelPackEntry(
                obj.getString("id"), obj.getString("version"), obj.getString("fileName"),
                obj.getString("sha256"), obj.getLong("sizeBytes"), obj.getString("downloadUrl"),
                (0 until names.length()).map { OcrScript.valueOf(names.getString(it).uppercase()) }.toSet()
            ).also { it.validate() }
        }
    }
}

data class InstalledPackInfo(
    val entry: ModelPackEntry,
    val file: File,
    val generation: Long,
    val activeLeaseCount: Int
)

data class ModelManifest(val packs: List<ModelPackEntry>) {
    companion object {
        fun parse(json: String): ModelManifest {
            val obj = JSONObject(json)
            val array = obj.optJSONArray("packs") ?: obj.getJSONArray("entries")
            return ModelManifest((0 until array.length()).map { ModelPackEntry.fromJson(array.getJSONObject(it)) })
        }
    }
}

class ModelLease internal constructor(
    val entry: ModelPackEntry, val file: File, private val release: () -> Unit
) : Closeable {
    private val closed = AtomicBoolean()
    override fun close() {
        if (closed.compareAndSet(false, true)) release()
    }
}

private fun ByteArray.hex() = joinToString("") { (it.toInt() and 255).toString(16).padStart(2, '0') }

/** Blocking installation and maintenance belong on an IO dispatcher. */
class ModelPackManager(modelsRootDir: File, private val client: OkHttpClient = OkHttpClient()) {
    constructor(context: Context, client: OkHttpClient = OkHttpClient()) :
        this(File(context.filesDir, "models"), client)

    companion object {
        const val DEFAULT_MAX_CACHE_BYTES = 160L * 1024 * 1024
        // Share leases across manager instances. Downloads never hold the lease lock.
        private val references = mutableMapOf<File, Int>()
        private val installLock = Any()
        // A reinstalled pack may reuse a path cached by another manager.
        private var publication = 0L
    }

    private val root = modelsRootDir.canonicalFile
    private data class Installed(val dir: File, val entry: ModelPackEntry, val generation: Long) {
        val file = File(dir, entry.fileName)
    }

    private val installed = mutableMapOf<File, Installed>()
    private var observedPublication = -1L

    private fun inventory(): List<Installed> {
        if (observedPublication != publication) {
            installed.clear()
            observedPublication = publication
        }
        val dirs = root.listFiles() ?: return emptyList()
        installed.keys.retainAll(dirs.toSet())
        return dirs.mapNotNull { dir ->
            if (!dir.name.startsWith("pack-") || !dir.isDirectory || Files.isSymbolicLink(dir.toPath())) {
                return@mapNotNull null
            }
            val item = installed[dir] ?: runCatching {
                val obj = JSONObject(File(dir, ".entry").readText())
                Installed(dir, ModelPackEntry.fromJson(obj), obj.getLong("generation"))
            }.getOrNull()?.also { installed[dir] = it } ?: return@mapNotNull null
            item.takeIf { it.file.isFile && it.file.length() == it.entry.sizeBytes }
        }
    }

    private fun find(script: OcrScript) = inventory().filter { script in it.entry.scripts }.maxByOrNull { it.generation }

    fun isReady(script: OcrScript): Boolean = synchronized(references) { find(script) != null }

    fun listInstalledPacks(): List<InstalledPackInfo> = synchronized(references) {
        inventory().sortedByDescending { it.generation }.map {
            InstalledPackInfo(it.entry, it.file, it.generation, references[it.file] ?: 0)
        }
    }

    fun totalInstalledBytes(): Long = synchronized(references) { inventory().sumOf { it.entry.sizeBytes } }

    fun uninstallPack(packId: String): Boolean = synchronized(installLock) {
        synchronized(references) {
            val matches = inventory().filter { it.entry.id == packId }
            if (matches.isEmpty() || matches.any { it.file in references }) return false
            matches.all {
                installed.remove(it.dir)
                deletePackTree(it.dir)
            }
        }
    }

    fun acquire(script: OcrScript): ModelLease? = synchronized(references) {
        val item = find(script) ?: return null
        val file = item.file
        val latest = installed.values.maxOfOrNull { it.file.lastModified() } ?: 0L
        file.setLastModified(maxOf(System.currentTimeMillis(), latest + 1))
        references[file] = (references[file] ?: 0) + 1
        ModelLease(item.entry, file) {
            synchronized(references) {
                val remaining = references.getValue(file) - 1
                if (remaining == 0) references.remove(file) else references[file] = remaining
            }
        }
    }

    fun trimToSize(maxBytes: Long = DEFAULT_MAX_CACHE_BYTES) = synchronized(references) {
        require(maxBytes >= 0)
        val items = inventory().sortedBy { it.file.lastModified() }
        var total = items.sumOf { it.entry.sizeBytes }
        for (item in items) {
            if (total <= maxBytes) break
            if (item.file in references || !item.file.delete()) continue
            total -= item.entry.sizeBytes
            deletePackTree(item.dir)
            installed.remove(item.dir)
        }
    }

    fun verifyFileSha256(file: File, expectedHex: String): Boolean {
        if (!digestPattern.matches(expectedHex) || !file.isFile) return false
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(65536)
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
        }
        return digest.digest().hex().equals(expectedHex, ignoreCase = true)
    }

    fun installPack(entry: ModelPackEntry, expectedSha256: String = entry.sha256): Result<File> =
        try {
            Result.success(synchronized(installLock) {
                entry.validate()
                require(entry.sha256.equals(expectedSha256, ignoreCase = true))
                install(entry)
            })
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (e: Exception) {
            Result.failure(e)
        }

    fun importLocalPack(entry: ModelPackEntry, sourceFile: File): Result<File> =
        try {
            Result.success(synchronized(installLock) {
                entry.validate()
                require(sourceFile.isFile && sourceFile.length() == entry.sizeBytes) { "Invalid model size" }
                require(verifyFileSha256(sourceFile, entry.sha256)) { "Model SHA-256 mismatch" }
                install(entry, sourceFile)
            })
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (e: Exception) {
            Result.failure(e)
        }

    private fun install(entry: ModelPackEntry, sourceFile: File? = null): File {
        val metadata = entry.json()
        val key = MessageDigest.getInstance("SHA-256").digest(metadata.toString().toByteArray()).hex()
        val target = File(root, "pack-$key")
        val finalFile = File(target, entry.fileName)
        if (target.exists()) {
            val existing = synchronized(references) { inventory().firstOrNull { it.dir == target } }
            val verified = existing != null && verifyFileSha256(finalFile, entry.sha256)
            synchronized(references) {
                if (verified && finalFile.isFile) return finalFile
                if (target.exists()) {
                    check(finalFile !in references)
                    check(deletePackTree(target))
                    installed.remove(target)
                }
            }
        }

        // Keep resumable HTTP state separate from short-lived local copies.
        if (sourceFile != null) {
            Files.createDirectories(root.toPath())
            val local = Files.createTempDirectory(root.toPath(), "stage-local-").toFile()
            try {
                val copy = sourceFile.copyTo(File(local, entry.fileName))
                require(copy.length() == entry.sizeBytes && verifyFileSha256(copy, entry.sha256))
                publish(local, target, metadata)
                return finalFile
            } finally {
                if (local.exists()) deletePackTree(local)
            }
        }

        val stage = File(root, "stage-$key")
        check(stage.mkdirs() || stage.isDirectory)
        val part = File(stage, ".part")
        val tag = File(stage, ".etag")
        val stagedFile = File(stage, entry.fileName)
        // Recover if the process stopped between the two renames.
        if (!part.exists() && stagedFile.isFile) {
            Files.move(stagedFile.toPath(), part.toPath(), ATOMIC_MOVE)
        }
        if (part.length() != entry.sizeBytes) download(entry, part, tag)
        check(part.length() == entry.sizeBytes) { "Incomplete model download" }
        if (!verifyFileSha256(part, entry.sha256)) {
            part.delete()
            tag.delete()
            error("Model SHA-256 mismatch")
        }
        tag.delete()
        Files.move(part.toPath(), stagedFile.toPath(), ATOMIC_MOVE)
        publish(stage, target, metadata)
        return finalFile
    }

    private fun publish(stage: File, target: File, metadata: JSONObject) {
        synchronized(references) {
            val generation = (inventory().maxOfOrNull { it.generation } ?: 0L) + 1
            File(stage, ".entry").writeText(metadata.put("generation", generation).toString())
            // Publish metadata and payload together. Previous versions keep their own paths.
            Files.move(stage.toPath(), target.toPath(), ATOMIC_MOVE)
            publication++
        }
    }

    private fun download(entry: ModelPackEntry, part: File, tag: File) {
        val etag = tag.takeIf { it.isFile }?.readText()?.takeIf { it.startsWith('"') && it.endsWith('"') }
        val offset = if (etag != null && part.length() in 1L until entry.sizeBytes) part.length() else 0L
        val request = Request.Builder().url(entry.downloadUrl).header("Accept-Encoding", "identity")
        if (offset > 0) {
            request.header("Range", "bytes=$offset-").header("If-Range", requireNotNull(etag))
        }
        client.newCall(request.build()).execute().use { response ->
            val append = response.code == 206
            val received = response.header("ETag")
            if (append) {
                val range = "bytes $offset-${entry.sizeBytes - 1}/${entry.sizeBytes}"
                if (offset == 0L || response.header("Content-Range") != range ||
                    (received != null && received != etag)
                ) {
                    tag.delete()
                    error("Invalid resume response")
                }
            } else {
                if (response.code == 416) tag.delete()
                check(response.code == 200) { "HTTP ${response.code}" }
            }
            val input = checkNotNull(response.body).byteStream()
            FileOutputStream(part, append).use { output ->
                if (!append) {
                    tag.delete()
                    if (received != null) tag.writeText(received)
                }
                var remaining = entry.sizeBytes - if (append) offset else 0L
                val buffer = ByteArray(65536)
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    check(n <= remaining) { "Model exceeds declared size" }
                    output.write(buffer, 0, n)
                    remaining -= n
                }
                output.fd.sync()
            }
        }
    }
}
