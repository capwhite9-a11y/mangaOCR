package com.mangaocr.engine

import com.mangaocr.model.ArgbImage
import com.mangaocr.model.DetectorLineHint
import com.mangaocr.model.OcrScript
import com.mangaocr.model.PixelBox
import com.mangaocr.engine.checkOcrFrame
import com.mangaocr.pack.ModelLease
import kotlin.math.roundToInt

/** The caller owns the returned buffer until it is released to [pool]. */
internal fun cropAndNormalizeLine(
    image: ArgbImage, box: PixelBox, targetHeight: Int, rotateVertical: Boolean, pool: FloatArrayPool
): Pair<Int, FloatArray> {
    require(targetHeight > 0 && box.intersect(PixelBox(0, 0, image.width, image.height)) == box)
    val vertical = rotateVertical && box.height > box.width * 1.45f
    val srcW = if (vertical) box.height else box.width
    val srcH = if (vertical) box.width else box.height
    val width = maxOf(8, (srcW.toDouble() * targetHeight / srcH).roundToInt())
    require(width.toLong() * targetHeight <= Int.MAX_VALUE / 3)
    val plane = width * targetHeight
    val xs = SamplingAxis(width)
    val ys = SamplingAxis(targetHeight)
    // In a CCW crop, increasing output x walks down the frame and increasing y walks left.
    xs.prepare(width, 0, srcW, if (vertical) image.width else 1, 0f, width.toFloat() / srcW)
    ys.prepare(targetHeight, 0, srcH, if (vertical) -1 else image.width, 0f, targetHeight.toFloat() / srcH)
    val origin = box.top * image.width + if (vertical) box.right - 1 else box.left
    val out = pool.acquire(3 * plane)
    try {
        for (y in 0 until targetHeight) {
            val top = origin + ys.low[y]
            val bottom = origin + ys.high[y]
            val wy = ys.weight[y]
            for (x in 0 until width) {
                val wx = xs.weight[x]
                val a = image.pixels[top + xs.low[x]]
                val b = image.pixels[top + xs.high[x]]
                val c = image.pixels[bottom + xs.low[x]]
                val d = image.pixels[bottom + xs.high[x]]
                var index = y * width + x
                for (shift in 16 downTo 0 step 8) {
                    val u = ((a ushr shift) and 255) * (1 - wx) + ((b ushr shift) and 255) * wx
                    val v = ((c ushr shift) and 255) * (1 - wx) + ((d ushr shift) and 255) * wx
                    out[index] = (u + (v - u) * wy - 127.5f) / 127.5f
                    index += plane
                }
            }
        }
        return width to out
    } catch (failure: Throwable) {
        pool.release(out)
        throw failure
    }
}

class BatchedCtcComicRecognizer(
    private val runner: RecognizerTensorRunner,
    private val configProvider: (ModelLease) -> ComicPackConfig,
    private val thermalProvider: ThermalTierProvider = ThermalTierProvider { ThermalTier.NORMAL },
    private val pool: FloatArrayPool = FloatArrayPool()
) : ComicRecognizerSession {
    @Volatile
    var lastTelemetry: B2BatchTelemetry? = null
        private set

    override suspend fun recognizeLine(
        image: ArgbImage, line: DetectorLineHint, script: OcrScript,
        lease: ModelLease, isStillValid: () -> Boolean
    ): String = recognizeBatch(image, listOf(line), script, lease, isStillValid).firstOrNull().orEmpty()

    override suspend fun recognizeBatch(
        image: ArgbImage, lines: List<DetectorLineHint>, script: OcrScript,
        lease: ModelLease, isStillValid: () -> Boolean
    ): List<String> {
        checkOcrFrame(isStillValid)
        val start = System.nanoTime()
        val tier = thermalProvider.currentTier()
        if (tier.threadCount == 0) throw ComicModelNotReadyException("thermal_critical")
        val config = configProvider(lease)
        val height = config.recognizerHeight
        val frame = PixelBox(0, 0, image.width, image.height)
        val boxes = lines.map { it.bounds }
        val items = ArrayList<RecognitionJobItem>(lines.size)

        suspend fun execute(batches: List<BucketBatch>) =
            B2RecognitionScheduler.executeBatched(batches, tier, isStillValid) { batch, threads ->
                val width = batch.bucketWidthPx
                val results = mutableMapOf<String, CtcDecodeResult>()
                var offset = 0
                var previousSteps = 0
                do {
                    checkOcrFrame(isStillValid)
                    val count = batch.items.size
                    require(3L * height * width * count <= Int.MAX_VALUE)
                    val tensor = pool.acquire(count * 3 * height * width)
                    try {
                        batch.packInto(tensor, height, offset)
                        checkOcrFrame(isStillValid)
                        val output = runner.run(tensor, count, height, width, threads, lease)
                        checkOcrFrame(isStillValid)
                        val (logits, size, steps, vocab) = output
                        require(size == count && steps >= 0 && vocab > 0 &&
                            steps.toLong() * vocab == logits.size.toLong() / count && logits.size % count == 0)
                        val length = steps * vocab
                        batch.items.forEachIndexed { index, item ->
                            checkOcrFrame(isStillValid)
                            val slice = if (count == 1) logits else logits.copyOfRange(
                                index * length, (index + 1) * length
                            )
                            val decoded = CtcPostProcessor.decodeGreedy(
                                slice, steps, vocab, config.alphabet, config.blankIndex,
                                insertKoreanBlankSpaces = script == OcrScript.KOREAN,
                                isProbabilities = config.recognizerOutputIsProbabilities
                            )
                            val previous = results[item.id]
                            results[item.id] = if (previous == null) decoded else {
                                mergeWindows(previous, decoded, previousSteps, steps, width)
                            }
                        }
                        previousSteps = steps
                    } finally {
                        pool.release(tensor)
                    }
                    if (!batch.slidingWindow || offset + width >= batch.items.single().normalizedWidthPx) break
                    offset += width - WINDOW_OVERLAP
                } while (true)
                results
            }

        fun crop(box: PixelBox) = cropAndNormalizeLine(image, box, height, config.rotateVerticalLines, pool)

        try {
            for ((index, box) in boxes.withIndex()) {
                checkOcrFrame(isStillValid)
                val visible = box.intersect(frame) ?: continue
                val (width, data) = crop(visible)
                items += RecognitionJobItem(index.toString(), width, data)
            }
            val batches = B2RecognitionScheduler.planBuckets(items)
            val savings = B2RecognitionScheduler.computePaddingSavingsRatio(items, batches)
            val decoded = execute(batches).toMutableMap()
            val candidates = items.filter { decoded.getValue(it.id).needsEdgeReOcr }
                .sortedBy { decoded.getValue(it.id).meanConfidence }
                .take(config.maxEdgeReOcrPerFrame.coerceAtLeast(0))
            var retries = 0
            for (item in candidates) {
                checkOcrFrame(isStillValid)
                val original = boxes[item.id.toInt()]
                val expanded = CtcPostProcessor.computeSafeColumnCrop(original, boxes, null, frame)
                if (expanded.isEmpty || expanded == original || expanded.intersect(original) != original) continue
                val (width, data) = crop(expanded)
                try {
                    val retry = RecognitionJobItem(item.id, width, data)
                    retries++
                    val next = execute(B2RecognitionScheduler.planBuckets(listOf(retry))).getValue(item.id)
                    val old = decoded.getValue(item.id)
                    if (next.text.isNotBlank() && (next.meanConfidence > old.meanConfidence + 0.03f ||
                            (next.text.length > old.text.length && next.meanConfidence >= old.meanConfidence - 0.05f))
                    ) {
                        decoded[item.id] = next
                    }
                } finally {
                    pool.release(data)
                }
            }
            checkOcrFrame(isStillValid)
            lastTelemetry = B2BatchTelemetry(
                batches.size, (savings * 100).roundToInt(), retries, tier, (System.nanoTime() - start) / 1_000_000
            )
            return lines.indices.map { decoded[it.toString()]?.text.orEmpty() }
        } finally {
            items.forEach { pool.release(it.inputData) }
        }
    }

    // The pool clears reused buffers, including the right-hand padding.
    private fun BucketBatch.packInto(tensor: FloatArray, height: Int, offset: Int) {
        items.forEachIndexed { index, item ->
            val stride = item.normalizedWidthPx
            val length = minOf(bucketWidthPx, stride - offset)
            for (row in 0 until 3 * height) {
                val src = row * stride + offset
                val dest = (index * 3 * height + row) * bucketWidthPx
                item.inputData.copyInto(tensor, dest, src, src + length)
            }
        }
    }

    private fun mergeWindows(
        left: CtcDecodeResult, right: CtcDecodeResult, leftSteps: Int, rightSteps: Int, width: Int
    ): CtcDecodeResult {
        if (left.glyphs.isEmpty()) return right
        if (right.glyphs.isEmpty()) return left
        // Restrict suffix/prefix matching to the shared strip, allowing one step of CTC jitter.
        fun sharedSteps(steps: Int) = (steps.toLong() * WINDOW_OVERLAP + width - 1) / width
        val lastShared = sharedSteps(rightSteps)
        val firstShared = leftSteps - sharedSteps(leftSteps) - 1
        val prefix = right.glyphs.takeWhile { it.startStep <= lastShared }.size
        val suffix = left.glyphs.takeLastWhile { it.endStep >= firstShared }.size
        val overlap = (minOf(prefix, suffix) downTo 1).firstOrNull { n ->
            (0 until n).all { left.glyphs[left.glyphs.size - n + it].text == right.glyphs[it].text }
        } ?: 0
        val glyphs = left.glyphs + right.glyphs.drop(overlap)
        var skip = 0
        repeat(overlap) { i ->
            val token = right.glyphs[i].text
            if (!right.text.startsWith(token, skip)) skip++ // Korean blank-run space
            skip += token.length
        }
        fun uncertain(glyph: CtcGlyph) = glyph.confidence < 0.70f || glyph.top2Margin < 0.15f
        return CtcDecodeResult(
            left.text + right.text.drop(skip), glyphs,
            glyphs.sumOf { it.confidence.toDouble() }.toFloat() / glyphs.size,
            uncertain(glyphs.first()) || uncertain(glyphs.last())
        )
    }

    override fun close() = runner.close()

    private companion object {
        const val WINDOW_OVERLAP = 64
    }
}
