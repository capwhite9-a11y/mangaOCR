package com.mangaocr.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

enum class ThermalTier(val threadCount: Int) {
    NORMAL(4), MODERATE(2), CRITICAL(0)
}

data class RecognitionJobItem(val id: String, val normalizedWidthPx: Int, val inputData: FloatArray)

data class BucketBatch(
    val bucketWidthPx: Int,
    val items: List<RecognitionJobItem>,
    val slidingWindow: Boolean
)

/** Exact tensor lengths, in floats. Only idle buffers count towards the retention limits. */
class FloatArrayPool(
    private val maxPerSize: Int = 4,
    private val maxTotalFloats: Int = 2 * 1024 * 1024,
    private val maxBuffers: Int = 16
) {
    private val idle = mutableListOf<FloatArray>()
    private var retained = 0

    @Synchronized
    fun acquire(size: Int): FloatArray {
        val index = idle.indexOfLast { it.size == size }
        if (index < 0) return FloatArray(size)
        retained -= size
        return idle.removeAt(index).also { it.fill(0f) }
    }

    @Synchronized
    fun release(buffer: FloatArray) {
        if (buffer.isEmpty() || idle.size >= maxBuffers || buffer.size > maxTotalFloats - retained) return
        if (buffer in idle || idle.count { it.size == buffer.size } >= maxPerSize) return
        idle.add(buffer)
        retained += buffer.size
    }
}

object B2RecognitionScheduler {
    private val widths = intArrayOf(96, 160, 256, 384, 512, 768)

    fun planBuckets(items: List<RecognitionJobItem>): List<BucketBatch> {
        val groups = items.groupBy { item ->
            require(item.normalizedWidthPx > 0)
            widths.firstOrNull { it >= item.normalizedWidthPx } ?: Int.MAX_VALUE
        }
        return groups.toSortedMap().flatMap { (width, group) ->
            val maxBatch = when (width) {
                96, 160 -> 4
                256, 384 -> 3
                512, 768 -> 2
                else -> 1
            }
            group.chunked(maxBatch).map {
                BucketBatch(minOf(width, widths.last()), it, slidingWindow = width > widths.last())
            }
        }
    }

    /** Relative to padding every item to the longest input. Sliding windows assume zero overlap. */
    fun computePaddingSavingsRatio(items: List<RecognitionJobItem>, batches: List<BucketBatch>): Float {
        val longest = items.maxOfOrNull { it.normalizedWidthPx } ?: return 0f
        val baseline = longest.toLong() * items.size
        if (baseline <= 0L) return 0f
        val planned = batches.sumOf { batch ->
            val width = batch.bucketWidthPx.toLong()
            if (batch.slidingWindow) {
                batch.items.sumOf { ((it.normalizedWidthPx + width - 1) / width) * width }
            } else {
                width * batch.items.size
            }
        }
        return (1.0 - planned.toDouble() / baseline).coerceIn(0.0, 1.0).toFloat()
    }

    /** A critical tier returns no B2 results so the caller can fall back to ML Kit. */
    suspend fun <R> executeBatched(
        batches: List<BucketBatch>,
        thermalTier: ThermalTier,
        isStillValid: () -> Boolean,
        runBatch: suspend (BucketBatch, Int) -> Map<String, R>
    ): Map<String, R> {
        val context = currentCoroutineContext()
        fun checkPage() {
            context.ensureActive()
            if (!isStillValid()) throw CancellationException("OCR page changed")
        }

        val threads = thermalTier.threadCount
        if (threads == 0 || batches.isEmpty()) {
            checkPage()
            return emptyMap()
        }
        val results = linkedMapOf<String, R>()
        for (batch in batches) {
            checkPage()
            val output = runBatch(batch, threads)
            checkPage()
            results.putAll(output)
        }
        return results
    }
}
