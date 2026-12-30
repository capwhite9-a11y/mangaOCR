package com.mangaocr.engine

import com.mangaocr.model.PixelBox
import com.mangaocr.engine.B2RecognitionScheduler
import com.mangaocr.engine.CtcPostProcessor
import com.mangaocr.engine.FloatArrayPool
import com.mangaocr.engine.RecognitionJobItem
import com.mangaocr.engine.ThermalTier
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class B2RecognizerSchedulingTest {
    private val scheduler = B2RecognitionScheduler
    private val ctc = CtcPostProcessor

    private fun decode(vararg labels: Int, spaces: Boolean = false) = ctc.decodeGreedy(
        FloatArray(labels.size * 5) { if (labels[it / 5] == it % 5) 10f else 0f },
        labels.size, 5, listOf("", "하", "나", "둘", "셋"), insertKoreanBlankSpaces = spaces
    )

    private fun jobs(vararg widths: Int) = widths.mapIndexed { index, width ->
        RecognitionJobItem(index.toString(), width, FloatArray(0))
    }

    @Test
    fun mergesRunsButKeepsRepeatedLabelAfterBlank() {
        val result = decode(0, 1, 1, 0, 1, 2, 2, 0)
        assertEquals("하하나", result.text)
        assertEquals(listOf(1 to 2, 4 to 4, 5 to 6), result.glyphs.map { it.startStep to it.endStep })
        assertTrue(result.meanConfidence > 0.99f)
        assertFalse(result.needsEdgeReOcr)
    }

    @Test
    fun blankOnlyHasNoEdges() {
        val result = decode(0, 0)
        assertEquals("", result.text)
        assertTrue(result.glyphs.isEmpty())
        assertEquals(0f, result.meanConfidence, 0f)
        assertFalse(result.needsEdgeReOcr)
    }

    @Test
    fun weakFirstGlyphTriggersRetryEvenWithLargeMargin() {
        val result = ctc.decodeGreedy(floatArrayOf(0f, 1f, 0f, 0f, 0f, 9f), 2, 3, listOf("A", "B"))
        assertEquals("AB", result.text)
        assertEquals(0.5761f, result.glyphs.first().confidence, 0.0001f)
        assertEquals(0.3642f, result.glyphs.first().top2Margin, 0.0001f)
        assertTrue(result.needsEdgeReOcr)
    }

    @Test
    fun nearlyTiedLastGlyphPreservesTextAndRequestsRetry() {
        val result = ctc.decodeGreedy(
            floatArrayOf(9f, 0f, 0f, 1000f, 0f, 1000.1f), 2, 3, listOf("A", "9"), blankIndex = 1
        )
        assertEquals("A9", result.text)
        assertEquals(0.05f, result.glyphs.last().top2Margin, 0.001f)
        assertTrue(result.needsEdgeReOcr)
    }

    @Test
    fun uncertainInteriorAloneDoesNotTriggerRetry() {
        val result = ctc.decodeGreedy(
            floatArrayOf(0f, 9f, 0f, 0f, 1f, 1.1f, 0f, 9f, 0f), 3, 3, listOf("A", "B")
        )
        assertEquals("ABA", result.text)
        assertFalse(result.needsEdgeReOcr)
    }

    @Test
    fun koreanSpacingUsesMedianAndNonzeroMad() {
        // Gaps 0, 1, 3, 5, 1 give median 1, MAD 1 and threshold 3.5.
        val labels = intArrayOf(1, 2, 0, 3, 0, 0, 0, 4, 0, 0, 0, 0, 0, 1, 0, 2)
        val result = decode(*labels, spaces = true)
        assertEquals("하나둘셋 하나", result.text)
        assertEquals("하나둘셋하나", decode(*labels).text)
        assertEquals(6, result.glyphs.size)
    }

    @Test
    fun shortBlankBetweenRepeatedGlyphsIsNotASpaceEvenWithZeroMad() {
        assertEquals("하하나둘셋 하나", decode(1, 0, 0, 1, 2, 3, 4, 0, 0, 0, 1, 2, spaces = true).text)
    }

    @Test
    fun cropRoundsOddGapsInwardAndIntersectsBubbleAndFrame() {
        val b = PixelBox(50, 40, 70, 120)
        val columns = listOf(PixelBox(81, 40, 99, 110), b, PixelBox(20, 30, 41, 90))
        val frame = PixelBox(10, 15, 200, 140)
        val bubble = PixelBox(30, 22, 100, 160)
        assertEquals(PixelBox(46, 22, 75, 140), ctc.computeSafeColumnCrop(b, columns, bubble, frame))
        assertEquals(PixelBox(32, 15, 88, 140), ctc.computeSafeColumnCrop(b, listOf(b), null, frame))
    }

    @Test
    fun overlappingColumnsHaveNoSafeCrop() {
        val b = PixelBox(50, 40, 70, 120)
        val columns = listOf(b, PixelBox(68, 40, 88, 100))
        assertTrue(ctc.computeSafeColumnCrop(b, columns, null, PixelBox(0, 0, 200, 200)).isEmpty)
    }

    @Test
    fun batchLimitsApplyAtEveryWidthAndSlidingWindowsStaySeparate() {
        val items = jobs(96, 96, 96, 96, 96, 97, 160, 161, 256, 256, 256, 384, 385, 512, 512, 768, 769, 900)
        val batches = scheduler.planBuckets(items)
        assertEquals(listOf(96, 96, 160, 256, 256, 384, 512, 512, 768, 768, 768), batches.map { it.bucketWidthPx })
        assertEquals(listOf(4, 1, 2, 3, 1, 1, 2, 1, 1, 1, 1), batches.map { it.items.size })
        assertEquals(items.takeLast(2), batches.filter { it.slidingWindow }.flatMap { it.items })
        assertEquals(items, batches.flatMap { it.items })
    }

    @Test
    fun mixedWidthsSaveAtLeastFortyPercentAgainstUniformPadding() {
        val items = jobs(80, 90, 150, 250, 768)
        val ratio = scheduler.computePaddingSavingsRatio(items, scheduler.planBuckets(items))
        assertTrue(ratio >= 0.40f)
        assertEquals(1f - 1376f / 3840f, ratio, 0.0001f)
        assertEquals(0f, scheduler.computePaddingSavingsRatio(emptyList(), emptyList()), 0f)
    }

    @Test
    fun stalePageCancelsBeforeNextBatchAndAfterFinalBatch() = runBlocking {
        for (count in 1..2) {
            val batches = scheduler.planBuckets(jobs(80, 256)).take(count)
            var calls = 0
            try {
                scheduler.executeBatched(batches, ThermalTier.NORMAL, { calls == 0 }) { batch, _ ->
                    calls++
                    mapOf(batch.items.single().id to "stale")
                }
                fail("Expected cancellation after the first batch")
            } catch (_: CancellationException) {
                assertEquals(1, calls)
            }
        }
    }

    @Test
    fun invalidPageSkipsFirstBatch() = runBlocking {
        try {
            scheduler.executeBatched<String>(scheduler.planBuckets(jobs(96)), ThermalTier.NORMAL, { false }) { _, _ ->
                error("Invalid page reached inference")
            }
            fail("Expected cancellation before inference")
        } catch (_: CancellationException) {
            // Expected.
        }
    }

    @Test
    fun cancelledCoroutineStopsEvenWhenPageRemainsValid() = runBlocking {
        var calls = 0
        try {
            coroutineScope {
                scheduler.executeBatched(scheduler.planBuckets(jobs(80, 160)), ThermalTier.NORMAL, { true }) { _, _ ->
                    calls++
                    cancel()
                    mapOf("0" to "discard")
                }
                fail("Cancelled batch returned a result")
            }
            fail("Expected coroutine cancellation")
        } catch (_: CancellationException) {
            assertEquals(1, calls)
        }
    }

    @Test
    fun thermalTierControlsThreadsAndCriticalSkipsInference() = runBlocking {
        val batches = scheduler.planBuckets(jobs(80, 160))
        for ((tier, threads) in listOf(ThermalTier.NORMAL to 4, ThermalTier.MODERATE to 2, ThermalTier.CRITICAL to 0)) {
            assertEquals(threads, tier.threadCount)
            val results = scheduler.executeBatched(batches, tier, { true }) { batch, actual ->
                assertTrue(actual > 0)
                mapOf(batch.items.single().id to actual)
            }
            val expected = if (threads == 0) emptyMap() else mapOf("0" to threads, "1" to threads)
            assertEquals(expected, results)
        }
    }

    @Test
    fun poolClearsReusedDataAndLimitsTotalRetention() {
        val pool = FloatArrayPool(maxTotalFloats = 4)
        val first = FloatArray(4) { 1f }
        val second = FloatArray(2)
        pool.release(first)
        pool.release(second)
        assertNotSame(second, pool.acquire(2))
        val reused = pool.acquire(4)
        assertSame(first, reused)
        assertTrue(reused.all { it == 0f })
    }
}
