package com.mangaocr.engine

import com.mangaocr.model.ArgbImage
import com.mangaocr.model.PixelBox
import kotlin.math.roundToInt

data class DetectionWindow(
    val cropBox: PixelBox, val inputSize: Int, val scale: Float, val padX: Float, val padY: Float
)

fun planDetectionWindows(contentBounds: PixelBox): List<DetectionWindow> {
    val b = contentBounds
    if (b.isEmpty) return emptyList()
    fun window(box: PixelBox, size: Int): DetectionWindow {
        val scale = size.toFloat() / maxOf(box.width, box.height)
        return DetectionWindow(box, size, scale, (size - box.width * scale) / 2, (size - box.height * scale) / 2)
    }
    // Each crop spans 5/9 of the long axis, sharing 1/5 of its length with the other crop.
    return when {
        b.height >= b.width * 1.8 -> {
            val span = (b.height * 5.0 / 9).roundToInt()
            listOf(window(b.copy(bottom = b.top + span), 768), window(b.copy(top = b.bottom - span), 768))
        }
        b.width >= b.height * 1.5 -> {
            val span = (b.width * 5.0 / 9).roundToInt()
            listOf(window(b.copy(right = b.left + span), 640), window(b.copy(left = b.right - span), 640))
        }
        else -> listOf(window(b, 640))
    }
}

internal class SamplingAxis(size: Int) {
    val low = IntArray(size)
    val high = IntArray(size)
    val weight = FloatArray(size)

    fun prepare(n: Int, start: Int, length: Int, stride: Int, pad: Float, scale: Float) {
        for (i in 0 until n) {
            val position = (i + 0.5f - pad) / scale
            if (position < 0f || position >= length) {
                low[i] = -1
                continue
            }
            val pixel = (position - 0.5f).coerceIn(0f, length - 1f)
            val base = pixel.toInt()
            low[i] = (start + base) * stride
            high[i] = (start + minOf(base + 1, length - 1)) * stride
            weight[i] = pixel - base
        }
    }
}

/** Confine to one inference worker. Returned tensors are borrowed until the next fill. */
class DetectorWorkspace(maxInputSize: Int = 768) {
    internal val x = SamplingAxis(maxInputSize)
    internal val y = SamplingAxis(maxInputSize)
    private val buffers = mutableMapOf<Int, FloatArray>()
    internal fun tensor(size: Int): FloatArray {
        require(size in 1..x.low.size)
        return buffers.getOrPut(size) { FloatArray(3 * size * size) }
    }
}

private val IMAGENET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
private val IMAGENET_INV_STD = floatArrayOf(1f / (255f * 0.229f), 1f / (255f * 0.224f), 1f / (255f * 0.225f))
private val IMAGENET_OFFSET = floatArrayOf(0.485f / 0.229f, 0.456f / 0.224f, 0.406f / 0.225f)

fun fillLetterboxNchw(
    image: ArgbImage,
    window: DetectionWindow,
    workspace: DetectorWorkspace,
    useImageNetNorm: Boolean = false
): FloatArray {
    val (box, n, scale, padX, padY) = window
    require(scale > 0 && !box.isEmpty && box.left >= 0 && box.top >= 0 &&
        box.right <= image.width && box.bottom <= image.height)
    val out = workspace.tensor(n)
    val x = workspace.x
    val y = workspace.y
    x.prepare(n, box.left, box.width, 1, padX, scale)
    y.prepare(n, box.top, box.height, image.width, padY, scale)
    val pixels = image.pixels
    val plane = n * n
    out.fill(0f) // neutral gray / mean padding
    for (row in 0 until n) {
        val top = y.low[row]
        if (top < 0) continue
        val bottom = y.high[row]
        val wy = y.weight[row]
        for (col in 0 until n) {
            val left = x.low[col]
            if (left < 0) continue
            val right = x.high[col]
            val wx = x.weight[col]
            val a = pixels[top + left]
            val b = pixels[top + right]
            val c = pixels[bottom + left]
            val d = pixels[bottom + right]
            var index = row * n + col
            var channel = 0
            for (shift in 16 downTo 0 step 8) {
                val v0 = ((a ushr shift) and 255) * (1f - wx) + ((b ushr shift) and 255) * wx
                val v1 = ((c ushr shift) and 255) * (1f - wx) + ((d ushr shift) and 255) * wx
                val value = v0 + (v1 - v0) * wy
                out[index] = if (useImageNetNorm) {
                    value * IMAGENET_INV_STD[channel] - IMAGENET_OFFSET[channel]
                } else {
                    (value - 127.5f) / 127.5f
                }
                index += plane
                channel++
            }
        }
    }
    return out
}

fun mapInputBoxToFrame(
    left: Float, top: Float, right: Float, bottom: Float, window: DetectionWindow, clampTo: PixelBox
): PixelBox? {
    val (box, _, scale, px, py) = window
    if (scale <= 0 || !(left < right && top < bottom)) return null
    fun x(v: Float) = (box.left + (v - px) / scale).roundToInt()
    fun y(v: Float) = (box.top + (v - py) / scale).roundToInt()
    return PixelBox(x(left), y(top), x(right), y(bottom)).intersect(box)?.intersect(clampTo)
}

fun nmsFlat(
    lefts: FloatArray, tops: FloatArray, rights: FloatArray, bottoms: FloatArray,
    scores: FloatArray, count: Int, iouThreshold: Float
): IntArray {
    require(count >= 0 && count <= lefts.size && count <= tops.size && count <= rights.size &&
        count <= bottoms.size && count <= scores.size && iouThreshold in 0f..1f)
    val areas = FloatArray(count)
    val kept = IntArray(count)
    var size = 0
    for (i in 0 until count) {
        if (rights[i] > lefts[i] && bottoms[i] > tops[i] && scores[i].isFinite()) {
            areas[i] = (rights[i] - lefts[i]) * (bottoms[i] - tops[i])
        }
    }
    // Select the best remaining score directly. Equal scores retain input order.
    while (true) {
        var best = -1
        for (i in 0 until count) {
            if (areas[i] > 0 && (best < 0 || scores[i] > scores[best])) best = i
        }
        if (best < 0) break
        kept[size++] = best
        val area = areas[best]
        areas[best] = 0f
        for (i in 0 until count) {
            if (areas[i] <= 0f) continue
            val w = minOf(rights[i], rights[best]) - maxOf(lefts[i], lefts[best])
            if (w <= 0f) continue
            val h = minOf(bottoms[i], bottoms[best]) - maxOf(tops[i], tops[best])
            if (h <= 0f) continue
            val overlap = w * h
            if (overlap > iouThreshold * (area + areas[i] - overlap)) areas[i] = 0f
        }
    }
    return kept.copyOf(size)
}
