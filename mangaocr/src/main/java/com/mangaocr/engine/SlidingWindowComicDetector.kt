package com.mangaocr.engine

import com.mangaocr.model.ArgbImage
import com.mangaocr.model.ComicDetectorHints
import com.mangaocr.model.DetectorBubbleHint
import com.mangaocr.model.DetectorLineHint
import com.mangaocr.model.Mask2D
import com.mangaocr.model.OcrScript
import com.mangaocr.model.PixelBox
import com.mangaocr.engine.checkOcrFrame
import com.mangaocr.pack.ModelLease
import kotlin.math.roundToInt
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class SlidingWindowComicDetector(
    private val runner: DetectorTensorRunner,
    private val configProvider: (ModelLease) -> ComicPackConfig,
    private val thermalProvider: ThermalTierProvider = ThermalTierProvider { ThermalTier.NORMAL },
    private val workspace: DetectorWorkspace = DetectorWorkspace()
) : ComicDetectorSession {
    @Volatile
    var lastTelemetry: B2DetectorTelemetry? = null
        private set

    private val workspaceLock = Mutex()

    override suspend fun detect(
        image: ArgbImage, contentBounds: PixelBox, script: OcrScript,
        lease: ModelLease, isStillValid: () -> Boolean
    ): ComicDetectorHints = workspaceLock.withLock {
        checkOcrFrame(isStillValid)
        val start = System.nanoTime()
        val tier = thermalProvider.currentTier()
        if (tier.threadCount == 0) throw ComicModelNotReadyException("thermal_critical")
        val config = configProvider(lease)
        val windows = planDetectionWindows(contentBounds)
        val bubbleCandidates = mutableListOf<Candidate>()
        val lineCandidates = mutableListOf<Candidate>()
        val useImageNetNorm = config.detectorNormalization == "imagenet"
        for (window in windows) {
            checkOcrFrame(isStillValid)
            val input = fillLetterboxNchw(image, window, workspace, useImageNetNorm = useImageNetNorm)
            checkOcrFrame(isStillValid)
            val output = runner.run(input, window.inputSize, tier.threadCount, lease)
            checkOcrFrame(isStillValid)
            for (i in 0 until output.count) {
                val score = output.scores[i]
                if (!score.isFinite() || score < config.scoreThreshold) continue
                val box = mapInputBoxToFrame(
                    output.lefts[i], output.tops[i], output.rights[i], output.bottoms[i],
                    window, contentBounds
                ) ?: continue
                when (output.classIds[i]) {
                    0 -> lineCandidates += Candidate(box, score, output.extractMask(box, window))
                    1 -> bubbleCandidates += Candidate(box, score)
                }
            }
        }
        checkOcrFrame(isStillValid)
        val bubbles = bubbleCandidates.suppress(config.nmsIouThreshold).mapIndexed { id, item ->
            DetectorBubbleHint(id, item.box, item.score)
        }
        val lines = lineCandidates.suppress(config.nmsIouThreshold).map {
            DetectorLineHint(it.box, confidence = it.score, glyphMask = it.mask)
        }
        checkOcrFrame(isStillValid)
        lastTelemetry = B2DetectorTelemetry(
            windows.size, bubbles.size, lines.size, tier, (System.nanoTime() - start) / 1_000_000
        )
        ComicDetectorHints(bubbles, lines)
    }

    private data class Candidate(val box: PixelBox, val score: Float, val mask: Mask2D? = null)

    private fun List<Candidate>.suppress(threshold: Float): List<Candidate> {
        val kept = nmsFlat(
            FloatArray(size) { this[it].box.left.toFloat() },
            FloatArray(size) { this[it].box.top.toFloat() },
            FloatArray(size) { this[it].box.right.toFloat() },
            FloatArray(size) { this[it].box.bottom.toFloat() },
            FloatArray(size) { this[it].score }, size, threshold
        )
        return kept.map { this[it] }
    }

    private fun DetectorTensorOutput.extractMask(box: PixelBox, window: DetectionWindow): Mask2D? {
        val prob = textMaskProb ?: return null
        if (maskWidth <= 0 || maskHeight <= 0 || maskWidth.toLong() * maskHeight > prob.size) return null
        // Project frame pixel centers into the probability grid before selecting the nearest cell.
        fun cell(offset: Int, pad: Float, size: Int) =
            (((offset + 0.5f) * window.scale + pad) * size / window.inputSize).toInt().coerceIn(0, size - 1)

        val xs = IntArray(box.width) { cell(box.left + it - window.cropBox.left, window.padX, maskWidth) }
        val alpha = ByteArray(box.width * box.height)
        var dest = 0
        for (y in box.top until box.bottom) {
            val row = cell(y - window.cropBox.top, window.padY, maskHeight) * maskWidth
            for (x in xs) {
                val p = prob[row + x]
                alpha[dest++] = if (p > 0f) (p.coerceAtMost(1f) * 255).roundToInt().toByte() else 0
            }
        }
        return Mask2D(box.left, box.top, box.width, box.height, alpha)
    }

    override fun close() = runner.close()
}
