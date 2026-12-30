package com.mangaocr.engine

import android.graphics.Bitmap
import com.mangaocr.diagnostics.B2FallbackReason
import com.mangaocr.model.ArgbImage
import com.mangaocr.model.ComicDetectorHints
import com.mangaocr.model.DetectorBubbleHint
import com.mangaocr.model.DetectorLineHint
import com.mangaocr.model.MangaOcrResult
import com.mangaocr.model.Mask2D
import com.mangaocr.model.OcrScript
import com.mangaocr.model.PixelBox
import com.mangaocr.model.RecognizedLine
import com.mangaocr.model.TextOrientation
import com.mangaocr.pack.ModelLease
import com.mangaocr.pack.ModelPackEntry
import com.mangaocr.pack.ModelPackManager
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okio.Buffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MangaOcrEngineAndGrouperTest {

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { (it.toInt() and 255).toString(16).padStart(2, '0') }

    private fun installDummyPack(dir: File, script: OcrScript = OcrScript.JAPANESE): ModelPackManager {
        val manager = ModelPackManager(dir)
        val payload = File(dir, "pack-${script.name.lowercase()}.zip").apply {
            writeBytes("dummy-pack-$script".toByteArray())
        }
        val entry = ModelPackEntry(
            id = "test-${script.name.lowercase()}",
            version = "1.0.0",
            fileName = payload.name,
            sha256 = sha256(payload.readBytes()),
            sizeBytes = payload.length(),
            downloadUrl = "https://example.invalid/${payload.name}",
            scripts = setOf(script)
        )
        assertTrue(manager.importLocalPack(entry, payload).isSuccess)
        return manager
    }

    @Test
    fun readingOrderGrouperOrdersVerticalJapaneseColumnsRightToLeftAndFusesMasks() {
        val m1 = Mask2D(200, 100, 20, 40, ByteArray(800) { 220.toByte() })
        val m2 = Mask2D(160, 100, 20, 40, ByteArray(800) { 180.toByte() })
        val m3 = Mask2D(120, 100, 20, 40, ByteArray(800) { 250.toByte() })
        val bubbleHint = DetectorBubbleHint(0, PixelBox(110, 90, 230, 150), 0.92f)
        val lines = listOf(
            RecognizedLine("ひと休みしよう", PixelBox(120, 100, 140, 140), 0.98f, TextOrientation.VERTICAL, glyphMask = m3),
            RecognizedLine("ちょうどいい", PixelBox(200, 100, 220, 140), 0.97f, TextOrientation.VERTICAL, glyphMask = m1),
            RecognizedLine("あっちのベンチで", PixelBox(160, 100, 180, 140), 0.99f, TextOrientation.VERTICAL, glyphMask = m2)
        )
        val bubbles = ReadingOrderGrouper.group(lines, OcrScript.JAPANESE, ComicDetectorHints(bubbles = listOf(bubbleHint)))
        assertEquals(1, bubbles.size)
        assertEquals("ちょうどいいあっちのベンチでひと休みしよう", bubbles[0].mergedText)
        assertEquals(TextOrientation.VERTICAL, bubbles[0].orientation)
        val fused = bubbles[0].detectorGlyphMask
        assertNotNull(fused)
        assertEquals(220, fused!!.alphaAt(205, 110))
        assertEquals(180, fused.alphaAt(165, 110))
        assertEquals(250, fused.alphaAt(125, 110))
    }

    @Test
    fun endToEndEngineRunsSlidingWindowDetectorAndBatchedCtcRecognizer() = runBlocking {
        val dir = Files.createTempDirectory("mangaocr-e2e").toFile()
        try {
            val packs = installDummyPack(dir, OcrScript.JAPANESE)
            val img = ArgbImage(200, 200, IntArray(200 * 200) { 0xFFFFFFFF.toInt() })
            val config = ComicPackConfig(
                recognizerHeight = 48,
                alphabet = listOf("あ", "い", "う", " "),
                scoreThreshold = 0.4f,
                recognizerOutputIsProbabilities = true
            )
            val detRunner = object : DetectorTensorRunner {
                override fun run(inputNchw: FloatArray, inputSize: Int, threads: Int, lease: ModelLease): DetectorTensorOutput {
                    val scale = inputSize / 200f
                    return DetectorTensorOutput(
                        lefts = floatArrayOf(120f * scale, 70f * scale),
                        tops = floatArrayOf(40f * scale, 40f * scale),
                        rights = floatArrayOf(150f * scale, 100f * scale),
                        bottoms = floatArrayOf(160f * scale, 160f * scale),
                        scores = floatArrayOf(0.95f, 0.92f),
                        classIds = intArrayOf(0, 0),
                        count = 2
                    )
                }
            }
            val recRunner = object : RecognizerTensorRunner {
                override fun run(
                    inputNchw: FloatArray, batchSize: Int, height: Int, width: Int, threads: Int, lease: ModelLease
                ): RecognizerTensorOutput {
                    // Vocab size = 5: [0=blank, 1="あ", 2="い", 3="う", 4=" "]
                    val steps = 3
                    val vocab = 5
                    val logits = FloatArray(batchSize * steps * vocab)
                    for (b in 0 until batchSize) {
                        val base = b * steps * vocab
                        logits[base + 1] = 0.96f // step 0 -> あ
                        logits[base + vocab + 0] = 0.98f // step 1 -> blank
                        logits[base + 2 * vocab + (if (b == 0) 2 else 3)] = 0.95f // step 2 -> い or う
                    }
                    return RecognizerTensorOutput(logits, batchSize, steps, vocab)
                }
            }
            val detector = SlidingWindowComicDetector(detRunner, { config })
            val recognizer = BatchedCtcComicRecognizer(recRunner, { config })
            val engine = MangaOcrEngine(packs, detector, recognizer)

            val result = engine.recognizeArgb(img, OcrScript.JAPANESE)
            assertEquals(2, result.rawLines.size)
            assertEquals(1, result.bubbles.size)
            assertEquals("あいあう", result.bubbles[0].mergedText)
            assertEquals("comic", result.telemetry?.backendName)
            assertTrue((result.telemetry?.bucketCount ?: 0) >= 1)
            engine.close()
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun selectorTripsCircuitAfterThreeErrorsAndPropagatesCancellation() = runBlocking {
        val dir = Files.createTempDirectory("mangaocr-sel").toFile()
        try {
            val packs = installDummyPack(dir, OcrScript.JAPANESE)
            val img = ArgbImage(32, 32, IntArray(32 * 32))
            var now = 1000L
            var failPrimary = true
            val primary = object : MangaOcrBackend {
                override val backendId = "comic"
                override suspend fun recognize(bitmap: Bitmap, script: OcrScript, contentBounds: PixelBox?, isStillValid: () -> Boolean) =
                    error("unused")
                override suspend fun recognizeArgb(image: ArgbImage, script: OcrScript, contentBounds: PixelBox, isStillValid: () -> Boolean): MangaOcrResult {
                    if (failPrimary) throw IllegalStateException("native_err")
                    return MangaOcrResult(emptyList(), emptyList())
                }
                override fun close() {}
            }
            val fallback = object : MangaOcrBackend {
                override val backendId = "mlkit"
                override suspend fun recognize(bitmap: Bitmap, script: OcrScript, contentBounds: PixelBox?, isStillValid: () -> Boolean) =
                    error("unused")
                override suspend fun recognizeArgb(image: ArgbImage, script: OcrScript, contentBounds: PixelBox, isStillValid: () -> Boolean) =
                    MangaOcrResult(emptyList(), emptyList())
                override fun close() {}
            }
            val selector = MangaOcrSelector(packs, primary, fallback, clockMs = { now })

            repeat(2) {
                val r = selector.recognizeArgb(img, OcrScript.JAPANESE)
                assertEquals(B2FallbackReason.INFERENCE_ERROR, r.telemetry?.fallbackReason)
            }
            val third = selector.recognizeArgb(img, OcrScript.JAPANESE)
            assertEquals(B2FallbackReason.CIRCUIT_OPEN, third.telemetry?.fallbackReason)

            // During 60s cooldown, primary is skipped even if recovered
            failPrimary = false
            now += 30_000L
            assertEquals(B2FallbackReason.CIRCUIT_OPEN, selector.recognizeArgb(img, OcrScript.JAPANESE).telemetry?.fallbackReason)

            // After 60s cooldown, primary resumes
            now += 35_000L
            assertEquals(null, selector.recognizeArgb(img, OcrScript.JAPANESE).telemetry)

            // Cancellation must propagate instead of falling back
            val cancelled = runCatching {
                selector.recognizeArgb(img, OcrScript.JAPANESE, isStillValid = { false })
            }.exceptionOrNull()
            assertTrue(cancelled is CancellationException)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun preprocessorPlansWebtoonAndDoubleSpreadWindowsAndRunsNms() {
        val tall = planDetectionWindows(PixelBox(0, 0, 800, 2000))
        assertEquals(2, tall.size)
        assertEquals(768, tall[0].inputSize)

        val wide = planDetectionWindows(PixelBox(0, 0, 1600, 900))
        assertEquals(2, wide.size)
        assertEquals(640, wide[0].inputSize)

        val square = planDetectionWindows(PixelBox(0, 0, 900, 900))
        assertEquals(1, square.size)

        val kept = nmsFlat(
            lefts = floatArrayOf(10f, 12f, 200f),
            tops = floatArrayOf(10f, 12f, 200f),
            rights = floatArrayOf(50f, 52f, 240f),
            bottoms = floatArrayOf(50f, 52f, 240f),
            scores = floatArrayOf(0.9f, 0.8f, 0.85f),
            count = 3,
            iouThreshold = 0.45f
        )
        assertEquals(2, kept.size)
        assertEquals(0, kept[0])
        assertEquals(2, kept[1])
    }

    @Test
    fun modelPackManagerSupportsHttpRangeResumeAndSha256Check() {
        val dir = Files.createTempDirectory("mangaocr-resume").toFile()
        val server = MockWebServer()
        try {
            val payload = ByteArray(128 * 1024) { (it * 31).toByte() }
            val expectedSha = sha256(payload)
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .addHeader("ETag", "\"v1\"")
                    .setBody(Buffer().write(payload, 0, 64 * 1024))
            )
            server.enqueue(
                MockResponse()
                    .setResponseCode(206)
                    .addHeader("ETag", "\"v1\"")
                    .addHeader("Content-Range", "bytes ${64 * 1024}-${payload.size - 1}/${payload.size}")
                    .setBody(Buffer().write(payload, 64 * 1024, payload.size - 64 * 1024))
            )
            server.start()
            val entry = ModelPackEntry(
                id = "resume-jp",
                version = "1.0",
                fileName = "jp.zip",
                sha256 = expectedSha,
                sizeBytes = payload.size.toLong(),
                downloadUrl = server.url("/jp.zip").toString(),
                scripts = setOf(OcrScript.JAPANESE)
            )
            val manager = ModelPackManager(dir)
            // First attempt fails halfway, second resumes from 64KB via 206
            assertFalse(manager.installPack(entry).isSuccess)
            val ok = manager.installPack(entry)
            assertTrue(ok.isSuccess)
            assertTrue(manager.isReady(OcrScript.JAPANESE))
        } finally {
            server.shutdown()
            dir.deleteRecursively()
        }
    }
}
