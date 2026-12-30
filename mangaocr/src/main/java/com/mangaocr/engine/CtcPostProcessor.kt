package com.mangaocr.engine

import com.mangaocr.model.PixelBox
import java.lang.Character.UnicodeScript
import kotlin.math.abs
import kotlin.math.exp

/** Both step indices are inclusive. Scores are averages over the non-blank run. */
data class CtcGlyph(
    val text: String,
    val confidence: Float,
    val top2Margin: Float,
    val startStep: Int,
    val endStep: Int
)

data class CtcDecodeResult(
    val text: String,
    val glyphs: List<CtcGlyph>,
    val meanConfidence: Float,
    val needsEdgeReOcr: Boolean
)

object CtcPostProcessor {
    /** Row-major [timeSteps] x [vocabSize]. The alphabet may include or omit the blank. */
    fun decodeGreedy(
        logits: FloatArray,
        timeSteps: Int,
        vocabSize: Int,
        alphabet: List<String>,
        blankIndex: Int = 0,
        insertKoreanBlankSpaces: Boolean = false,
        isProbabilities: Boolean = false
    ): CtcDecodeResult {
        require(blankIndex in 0 until vocabSize)
        require(timeSteps.toLong() * vocabSize == logits.size.toLong())
        require(alphabet.size == vocabSize || alphabet.size == vocabSize - 1)

        val glyphs = mutableListOf<CtcGlyph>()
        var label = blankIndex
        var start = 0
        var confidenceSum = 0.0
        var marginSum = 0.0

        fun finishRun(untilStep: Int) {
            if (label == blankIndex) return
            val index = if (alphabet.size < vocabSize && label > blankIndex) label - 1 else label
            val count = untilStep - start
            glyphs += CtcGlyph(
                alphabet[index], (confidenceSum / count).toFloat(), (marginSum / count).toFloat(),
                start, untilStep - 1
            )
        }

        for (step in 0 until timeSteps) {
            val offset = step * vocabSize
            var winner = 0
            var best = Float.NEGATIVE_INFINITY
            var second = Float.NEGATIVE_INFINITY
            for (i in 0 until vocabSize) {
                val score = logits[offset + i]
                if (score > best) {
                    second = best
                    best = score
                    winner = i
                } else if (score > second) {
                    second = score
                }
            }
            require(best.isFinite()) { "Invalid logits at step $step" }
            if (winner != label) {
                finishRun(step)
                label = winner
                start = step
                confidenceSum = 0.0
                marginSum = 0.0
            }
            if (label == blankIndex) continue

            if (isProbabilities) {
                val top1 = best.coerceIn(0f, 1f).toDouble()
                val top2 = if (second.isFinite()) second.coerceIn(0f, 1f).toDouble() else 0.0
                confidenceSum += top1
                marginSum += (top1 - top2).coerceAtLeast(0.0)
            } else {
                // Subtract the winning logit so its unnormalized softmax weight is exactly 1.
                var sum = 0.0
                for (i in 0 until vocabSize) {
                    sum += exp((logits[offset + i] - best).toDouble())
                }
                confidenceSum += 1.0 / sum
                marginSum += (1.0 - exp((second - best).toDouble())) / sum
            }
        }
        finishRun(timeSteps)
        if (glyphs.isEmpty()) return CtcDecodeResult("", glyphs, 0f, false)

        val text = if (insertKoreanBlankSpaces && glyphs.size > 1) {
            restoreSpaces(glyphs)
        } else {
            glyphs.joinToString("") { it.text }
        }
        fun uncertain(glyph: CtcGlyph) = glyph.confidence < 0.70f || glyph.top2Margin < 0.15f
        return CtcDecodeResult(
            text, glyphs, glyphs.sumOf { it.confidence.toDouble() }.toFloat() / glyphs.size,
            uncertain(glyphs.first()) || uncertain(glyphs.last())
        )
    }

    private fun restoreSpaces(glyphs: List<CtcGlyph>): String {
        val gaps = glyphs.zipWithNext { a, b -> (b.startStep - a.endStep - 1).toDouble() }
        val median = median(gaps)
        val mad = median(gaps.map { abs(it - median) })
        val threshold = median + 2.5 * mad
        return buildString {
            append(glyphs.first().text)
            for (i in gaps.indices) {
                val next = glyphs[i + 1].text
                // Short blank runs can simply separate two copies of the same label.
                if (gaps[i] >= 3.0 && gaps[i] > threshold && isNotEmpty() && next.isNotEmpty()) {
                    val a = codePointBefore(length)
                    val b = next.codePointAt(0)
                    if (Character.isLetterOrDigit(a) && Character.isLetterOrDigit(b) &&
                        (UnicodeScript.of(a) == UnicodeScript.HANGUL || UnicodeScript.of(b) == UnicodeScript.HANGUL)
                    ) {
                        append(' ')
                    }
                }
                append(next)
            }
        }
    }

    private fun median(values: List<Double>): Double {
        val sorted = values.sorted()
        return (sorted[sorted.lastIndex / 2] + sorted[sorted.size / 2]) / 2.0
    }

    /** An empty box means there is no safe crop retaining the visible column. */
    fun computeSafeColumnCrop(
        columnBox: PixelBox,
        allColumnBoxes: List<PixelBox>,
        bubbleBounds: PixelBox?,
        frameBounds: PixelBox
    ): PixelBox {
        val empty = PixelBox(0, 0, 0, 0)
        val bounds = frameBounds.intersect(bubbleBounds ?: frameBounds) ?: return empty
        val b = columnBox
        if (b.intersect(bounds) == null) return empty
        val padX = (b.width * 0.55f).toInt().coerceIn(18, 48)
        val padY = (b.width * 1.15f).toInt().coerceIn(28, 64)
        val crop = b.expand(padX, padY).intersect(bounds) ?: return empty
        var left = crop.left
        var right = crop.right
        var top = crop.top
        var bottom = crop.bottom
        for (other in allColumnBoxes) {
            if (other == b || other.isEmpty || other.top >= crop.bottom || other.bottom <= crop.top) continue
            // Round odd gaps inward on both sides, independent of column reading order.
            when {
                other.right <= b.left -> left = maxOf(left, b.left - (b.left - other.right) / 2)
                other.left >= b.right -> right = minOf(right, b.right + (other.left - b.right) / 2)
                other.bottom <= b.top -> top = maxOf(top, other.bottom)
                other.top >= b.bottom -> bottom = minOf(bottom, other.top)
                other.intersect(crop) != null -> return empty
            }
        }
        return PixelBox(left, top, right, bottom)
    }
}
