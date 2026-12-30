package com.mangaocr.engine

import com.mangaocr.model.ArgbImage
import com.mangaocr.model.PixelBox
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class B2DbNetAndProbCtcTest {

    @Test
    fun dbNetDecoderExtractsSeparateBlobsAndPreservesProbMap() {
        val w = 64
        val h = 64
        val prob = FloatArray(w * h)
        // Blob 1: vertical column [10..17, 8..39]
        for (y in 8..39) for (x in 10..17) prob[y * w + x] = 0.85f
        // Blob 2: horizontal line [30..55, 45..52]
        for (y in 45..52) for (x in 30..55) prob[y * w + x] = 0.90f
        // Tiny noise blob (should be filtered out)
        prob[2 * w + 2] = 0.95f
        prob[2 * w + 3] = 0.95f

        val out = DbNetBoxDecoder.decode(prob, w, h, binThreshold = 0.30f, boxThreshold = 0.45f, unclipRatio = 1.5f)
        assertEquals(2, out.count)
        assertTrue(out.textMaskProb === prob)
        assertEquals(w, out.maskWidth)
        assertEquals(h, out.maskHeight)
        assertTrue(out.classIds.all { it == 0 })
        // First box covers blob 1 and unclips outward
        assertTrue(out.lefts[0] <= 10f && out.rights[0] >= 18f)
        assertTrue(out.tops[0] <= 8f && out.bottoms[0] >= 40f)
        // Second box covers blob 2
        assertTrue(out.lefts[1] <= 30f && out.rights[1] >= 56f)
        assertTrue(out.tops[1] <= 45f && out.bottoms[1] >= 53f)
    }

    @Test
    fun ctcDecodeHandlesPostSoftmaxProbabilitiesAccurately() {
        // Vocab size = 4: [0=blank, 1="あ", 2="い", 3=" "]
        val alphabet = listOf("あ", "い", " ")
        val probs = floatArrayOf(
            0.01f, 0.97f, 0.01f, 0.01f, // step 0 -> あ (0.97)
            0.98f, 0.01f, 0.005f, 0.005f, // step 1 -> blank
            0.02f, 0.02f, 0.94f, 0.02f // step 2 -> い (0.94)
        )
        val res = CtcPostProcessor.decodeGreedy(
            logits = probs,
            timeSteps = 3,
            vocabSize = 4,
            alphabet = alphabet,
            blankIndex = 0,
            isProbabilities = true
        )
        assertEquals("あい", res.text)
        assertTrue(res.meanConfidence > 0.95f)
        assertFalse(res.needsEdgeReOcr)
    }

    @Test
    fun imageNetLetterboxNormalizesWhiteAndBlackPixels() {
        val pixels = IntArray(4 * 4) { 0xFFFFFFFF.toInt() }
        val img = ArgbImage(4, 4, pixels)
        val win = DetectionWindow(PixelBox(0, 0, 4, 4), 4, 1f, 0f, 0f)
        val out = fillLetterboxNchw(img, win, DetectorWorkspace(8), useImageNetNorm = true)
        // White (1.0) -> (1 - 0.485)/0.229 ≈ 2.2489 for R, (1 - 0.456)/0.224 ≈ 2.4286 for G, (1 - 0.406)/0.225 ≈ 2.64 for B
        assertEquals((1f - 0.485f) / 0.229f, out[0], 0.01f)
        assertEquals((1f - 0.456f) / 0.224f, out[16], 0.01f)
        assertEquals((1f - 0.406f) / 0.225f, out[32], 0.01f)
    }

    @Test
    fun packConfigParsesDbNetAndProbabilityFlags() {
        val cfg = ComicPackConfig.parse(
            """{"detectorOutputMode":"DBNET","detectorNormalization":"IMAGENET","dbNetThreshold":0.28,"dbNetUnclipRatio":1.7,"recognizerOutputIsProbabilities":true}""",
            "あ\nい\n \n"
        )
        assertEquals("dbnet", cfg.detectorOutputMode)
        assertEquals("imagenet", cfg.detectorNormalization)
        assertEquals(0.28f, cfg.dbNetThreshold, 0.001f)
        assertEquals(1.7f, cfg.dbNetUnclipRatio, 0.001f)
        assertTrue(cfg.recognizerOutputIsProbabilities)
        assertEquals(listOf("あ", "い", " "), cfg.alphabet)
    }
}
