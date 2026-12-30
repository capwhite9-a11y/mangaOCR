package com.mangaocr.pack

import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.util.zip.ZipInputStream

data class UnpackedModelBundle(
    val detectorModel: File,
    val recognizerModel: File,
    val vocabFile: File,
    val configFile: File
)

// File.deleteRecursively follows directory links. Never descend through one during cleanup.
internal fun deletePackTree(file: File): Boolean {
    if (!Files.isSymbolicLink(file.toPath()) && file.isDirectory) {
        val children = file.listFiles() ?: return false
        for (child in children) if (!deletePackTree(child)) return false
    }
    return file.delete()
}

object ModelPackBundleExtractor {
    const val MAX_UNPACKED_BYTES = 200L * 1024 * 1024
    private val names = listOf("detector.ort", "recognizer.ort", "vocab.txt", "config.json")
    // Bounded lock striping avoids retaining paths after packs are evicted.
    private val locks = Array(64) { Any() }

    /** The caller holds a lease on the verified, immutable ZIP throughout extraction and use. */
    fun extract(zipFile: File, maxUnpackedBytes: Long = MAX_UNPACKED_BYTES): UnpackedModelBundle {
        require(maxUnpackedBytes > 0 && zipFile.isFile && !Files.isSymbolicLink(zipFile.toPath()))
        val parent = requireNotNull(zipFile.canonicalFile.parentFile)
        val target = File(parent, "unpacked")
        val temp = File(parent, "unpacked-tmp")
        require(zipFile.canonicalFile !in listOf(target, temp))
        return synchronized(locks[target.hashCode() and locks.lastIndex]) {
            val files = names.map { File(target, it) }
            val bundle = UnpackedModelBundle(files[0], files[1], files[2], files[3])
            val ready = File(target, ".ready")
            require(!Files.isSymbolicLink(target.toPath()) && !Files.isSymbolicLink(temp.toPath()))
            if ((files + ready).all { it.isFile && !Files.isSymbolicLink(it.toPath()) }) {
                var remaining = maxUnpackedBytes
                for (file in files) {
                    require(file.length() <= remaining)
                    remaining -= file.length()
                }
                return bundle
            }

            if (temp.exists()) check(deletePackTree(temp))
            check(temp.mkdir())
            try {
                validateDirectory(zipFile, maxUnpackedBytes)
                unpack(zipFile, temp, maxUnpackedBytes)
                check(File(temp, ".ready").createNewFile())
                if (target.exists()) check(deletePackTree(target))
                Files.move(temp.toPath(), target.toPath(), ATOMIC_MOVE)
                bundle
            } finally {
                if (temp.exists()) deletePackTree(temp)
            }
        }
    }

    private fun unpack(zipFile: File, temp: File, limit: Long) {
        val missing = names.toMutableSet()
        var remaining = limit
        val buffer = ByteArray(65536)
        ZipInputStream(zipFile.inputStream().buffered()).use { zip ->
            while (true) {
                val entry = zip.nextEntry ?: break
                require(!entry.isDirectory && missing.remove(entry.name)) { "Unexpected or duplicate ZIP entry" }
                val file = File(temp, entry.name)
                require(file.canonicalFile.parentFile == temp && file.createNewFile())
                require(entry.size <= remaining)
                file.outputStream().use { out ->
                    while (true) {
                        val count = zip.read(buffer)
                        if (count < 0) break
                        require(count.toLong() <= remaining) { "Model bundle exceeds size limit" }
                        remaining -= count
                        out.write(buffer, 0, count)
                    }
                }
            }
        }
        require(missing.isEmpty()) { "Missing files: $missing" }
    }

    // ZipEntry hides Unix file modes. Check the central directory as well as the streamed
    // local headers. B2 accepts only four flat, regular files in a single-disk classic ZIP.
    private fun validateDirectory(file: File, limit: Long) {
        RandomAccessFile(file, "r").use { input ->
            val tail = ByteArray(minOf(input.length(), 65535L + 22).toInt())
            val start = input.length() - tail.size
            input.seek(start)
            input.readFully(tail)
            val end = (tail.size - 22 downTo 0).firstOrNull {
                tail.uint(it) == 0x06054b50L && it + 22 + tail.word(it + 20) == tail.size
            } ?: throw IllegalArgumentException("Missing ZIP directory")
            require(tail.uint(end + 4) == 0L && tail.word(end + 8) == names.size &&
                tail.word(end + 10) == names.size) { "Expected all four B2 files" }
            val offset = tail.uint(end + 16)
            require(offset + tail.uint(end + 12) == start + end)
            input.seek(offset)
            val header = ByteArray(46)
            val missing = names.toMutableSet()
            var remaining = limit
            repeat(names.size) {
                require(input.filePointer + header.size <= start + end)
                input.readFully(header)
                require(header.uint(0) == 0x02014b50L && header.word(8) and 1 == 0)
                val type = header.word(40) and 0xf000
                require((type == 0 || type == 0x8000) && header.word(38) and 0x410 == 0) {
                    "Links and directories are forbidden"
                }
                val size = header.uint(24)
                require(size <= remaining) { "Model bundle exceeds size limit" }
                remaining -= size
                val length = header.word(28)
                require(length in 1..32 && input.filePointer + length <= start + end)
                val name = ByteArray(length)
                input.readFully(name)
                require(missing.remove(String(name, Charsets.US_ASCII))) { "Invalid B2 file name" }
                input.seek(input.filePointer + header.word(30) + header.word(32))
            }
            require(input.filePointer == start + end)
        }
    }

    private fun ByteArray.word(i: Int) = (this[i].toInt() and 255) or
        ((this[i + 1].toInt() and 255) shl 8)

    private fun ByteArray.uint(i: Int) = word(i).toLong() or (word(i + 2).toLong() shl 16)
}
