package com.mangaocr.pack

import com.mangaocr.model.OcrScript
import com.mangaocr.engine.OrtReflectionSession
import com.mangaocr.engine.OrtRuntimeProbe
import com.mangaocr.pack.ModelPackBundleExtractor
import com.mangaocr.pack.ModelPackEntry
import com.mangaocr.pack.ModelPackManager
import java.io.File
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class B2ModelBundleAndRuntimeTest {
    @get:Rule val temp = TemporaryFolder()
    private val script = OcrScript.JAPANESE
    private val root by lazy { temp.newFolder("models") }
    private val manager by lazy { ModelPackManager(root) }
    private val files = mapOf(
        "detector.ort" to "abcd", "recognizer.ort" to "efgh", "vocab.txt" to "ab", "config.json" to "{}"
    )

    private fun zip(contents: Map<String, String> = files): File = temp.newFile().also { file ->
        ZipOutputStream(file.outputStream()).use { output ->
            for ((name, data) in contents) {
                output.putNextEntry(ZipEntry(name))
                output.write(data.toByteArray())
                output.closeEntry()
            }
        }
    }

    private fun entry(file: File, version: String = "1"): ModelPackEntry {
        val sha = MessageDigest.getInstance("SHA-256").digest(file.readBytes())
            .joinToString("") { "%02x".format(it) }
        return ModelPackEntry("jp", version, "bundle.zip", sha, file.length(), "", setOf(script))
    }

    @Test fun localImportPublishesVerifiedCopy() {
        val source = zip()
        val model = entry(source)
        val copy = manager.importLocalPack(model, source).getOrThrow()
        assertTrue(copy != source && manager.verifyFileSha256(copy, model.sha256))
        assertTrue(ModelPackManager(root).isReady(script))
        assertEquals(copy, manager.importLocalPack(model, source).getOrThrow())
        assertEquals(1L, manager.listInstalledPacks().single().generation)
    }

    @Test fun invalidDigestLeavesNoStage() {
        val source = zip()
        assertTrue(manager.importLocalPack(entry(source).copy(sha256 = "0".repeat(64)), source).isFailure)
        assertFalse(manager.isReady(script))
        assertTrue(requireNotNull(root.list()).isEmpty())
    }

    @Test fun missingOrWrongLengthSourceFails() {
        val source = zip()
        val model = entry(source)
        assertTrue(manager.importLocalPack(model, temp.newFile()).isFailure)
        assertTrue(manager.importLocalPack(model, File(temp.root, "missing")).isFailure)
        assertEquals(0L, manager.totalInstalledBytes())
    }

    @Test fun inventoryTracksGenerationsAndSharedReferences() {
        val a = zip()
        val b = zip(files + ("vocab.txt" to "changed"))
        manager.importLocalPack(entry(a), a).getOrThrow()
        manager.importLocalPack(entry(b, "2"), b).getOrThrow()
        val other = ModelPackManager(root)
        requireNotNull(manager.acquire(script)).use {
            requireNotNull(other.acquire(script)).use {
                val items = manager.listInstalledPacks()
                assertEquals(listOf(2L, 1L), items.map { it.generation })
                assertEquals(listOf(2, 0), items.map { it.activeLeaseCount })
                assertEquals(a.length() + b.length(), other.totalInstalledBytes())
            }
            assertEquals(1, other.listInstalledPacks().first().activeLeaseCount)
        }
        assertEquals(0, manager.listInstalledPacks().first().activeLeaseCount)
    }

    @Test fun anotherManagerReinstallRefreshesCachedGeneration() {
        val source = zip()
        val model = entry(source)
        manager.importLocalPack(model, source).getOrThrow()
        assertEquals(1L, manager.listInstalledPacks().single().generation)
        val other = ModelPackManager(root)
        other.importLocalPack(model.copy(id = "other"), source).getOrThrow()
        assertTrue(other.uninstallPack(model.id))
        other.importLocalPack(model, source).getOrThrow()
        val latest = manager.listInstalledPacks().first()
        assertEquals(model, latest.entry)
        assertEquals(3L, latest.generation)
    }

    @Test fun leasedOlderVersionProtectsAllVersionsUntilReleased() {
        val source = zip()
        val old = manager.importLocalPack(entry(source), source).getOrThrow()
        val other = ModelPackManager(root)
        requireNotNull(manager.acquire(script)).use {
            ModelPackBundleExtractor.extract(old)
            manager.importLocalPack(entry(source, "2"), source).getOrThrow()
            assertFalse(other.uninstallPack("jp"))
            assertEquals(2, other.listInstalledPacks().size)
        }
        assertTrue(other.uninstallPack("jp"))
        assertEquals(0L, manager.totalInstalledBytes())
        assertTrue(requireNotNull(root.list()).isEmpty())
    }

    @Test fun readyMarkerReusesCompleteBundle() {
        val source = zip()
        val bundle = ModelPackBundleExtractor.extract(source)
        val outputs = listOf(bundle.detectorModel, bundle.recognizerModel, bundle.vocabFile, bundle.configFile)
        assertEquals(files, outputs.associate { it.name to it.readText() })
        assertTrue(File(temp.root, "unpacked/.ready").isFile)
        bundle.vocabFile.writeText("cached")
        assertEquals("cached", ModelPackBundleExtractor.extract(source).vocabFile.readText())
        assertTrue(bundle.configFile.delete())
        assertEquals("ab", ModelPackBundleExtractor.extract(source).vocabFile.readText())
    }

    private fun reject(source: File, limit: Long = 1024) {
        assertThrows(IllegalArgumentException::class.java) { ModelPackBundleExtractor.extract(source, limit) }
        assertFalse(File(temp.root, "unpacked").exists())
        assertFalse(File(temp.root, "unpacked-tmp").exists())
    }

    @Test fun rejectsTraversal() {
        reject(zip(files - "vocab.txt" + ("../escape.txt" to "bad")))
        assertFalse(File(temp.root, "escape.txt").exists())
    }

    @Test fun rejectsNestedAndAbsoluteNames() {
        for (name in listOf("a/vocab.txt", "/vocab.txt", "C:\\vocab.txt")) {
            reject(zip(files - "vocab.txt" + (name to "bad")))
        }
    }

    @Test fun rejectsOversizedEntry() {
        reject(zip(files + ("detector.ort" to "a".repeat(65536))), 64)
    }

    @Test fun enforcesCombinedSizeAndAcceptsExactLimit() {
        val source = zip()
        reject(source, 11)
        assertTrue(ModelPackBundleExtractor.extract(source, 12).configFile.isFile)
        assertThrows(IllegalArgumentException::class.java) { ModelPackBundleExtractor.extract(source, 11) }
    }

    @Test fun missingVocabularyLeavesNoPartialBundle() {
        reject(zip(files - "vocab.txt"))
    }

    private fun patchFirstHeader(source: File, patch: (ByteArray, Int) -> Unit) {
        val data = source.readBytes()
        val offset = (0..data.size - 4).first {
            data[it] == 80.toByte() && data[it + 1] == 75.toByte() &&
                data[it + 2] == 1.toByte() && data[it + 3] == 2.toByte()
        }
        patch(data, offset)
        source.writeBytes(data)
    }

    @Test fun rejectsUnixSymlinkMode() {
        val source = zip()
        patchFirstHeader(source) { data, start ->
            data[start + 5] = 3
            data[start + 41] = 0xa1.toByte()
        }
        reject(source)
    }

    @Test fun streamingLimitRejectsUnderreportedSize() {
        val source = zip(files + ("detector.ort" to "a".repeat(65536)))
        patchFirstHeader(source) { data, start -> data.fill(0, start + 24, start + 28) }
        reject(source, 64)
    }

    @Test fun absentRuntimeIsReported() {
        assertFalse(OrtRuntimeProbe.inspect().available)
    }

    @Test fun absentRuntimeFailsWithStateException() {
        val file = temp.newFile("detector.ort")
        assertThrows(IllegalStateException::class.java) { OrtReflectionSession.open(file).close() }
    }
}
