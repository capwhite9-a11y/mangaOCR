package com.mangaocr.model

import android.graphics.Bitmap
import android.graphics.Rect

enum class OcrScript(val displayName: String) {
    JAPANESE("日语（含英文）"),
    CHINESE("中文（含英文）"),
    KOREAN("韩语（含英文）"),
    LATIN("拉丁语系");

    companion object {
        fun fromName(name: String?): OcrScript =
            entries.firstOrNull { it.name.equals(name, ignoreCase = true) } ?: JAPANESE
    }
}

enum class TextOrientation {
    HORIZONTAL,
    VERTICAL,
    UNKNOWN
}

data class PixelBox(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int
) {
    val width: Int get() = (right - left).coerceAtLeast(0)
    val height: Int get() = (bottom - top).coerceAtLeast(0)
    val isEmpty: Boolean get() = width == 0 || height == 0
    val centerX: Int get() = (left + right) / 2
    val centerY: Int get() = (top + bottom) / 2

    fun intersect(other: PixelBox): PixelBox? {
        val l = maxOf(left, other.left)
        val t = maxOf(top, other.top)
        val r = minOf(right, other.right)
        val b = minOf(bottom, other.bottom)
        return if (r > l && b > t) PixelBox(l, t, r, b) else null
    }

    fun union(other: PixelBox): PixelBox = PixelBox(
        minOf(left, other.left),
        minOf(top, other.top),
        maxOf(right, other.right),
        maxOf(bottom, other.bottom)
    )

    fun expand(padX: Int, padY: Int): PixelBox =
        PixelBox(left - padX, top - padY, right + padX, bottom + padY)

    fun toAndroidRect(): Rect = Rect(left, top, right, bottom)

    companion object {
        fun fromAndroidRect(rect: Rect): PixelBox = PixelBox(rect.left, rect.top, rect.right, rect.bottom)
    }
}

/** Single-channel alpha/probability mask (0..255) anchored at (originX, originY) in frame pixels. */
data class Mask2D(
    val originX: Int,
    val originY: Int,
    val width: Int,
    val height: Int,
    val alpha: ByteArray
) {
    init {
        require(width >= 0 && height >= 0 && alpha.size == width * height) {
            "Mask2D size mismatch: ${alpha.size} vs ${width}x${height}"
        }
    }

    fun alphaAt(frameX: Int, frameY: Int): Int {
        val lx = frameX - originX
        val ly = frameY - originY
        if (lx !in 0 until width || ly !in 0 until height) return 0
        return alpha[ly * width + lx].toInt() and 0xFF
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is Mask2D) return false
        return originX == other.originX && originY == other.originY &&
            width == other.width && height == other.height && alpha.contentEquals(other.alpha)
    }

    override fun hashCode(): Int {
        var h = originX
        h = 31 * h + originY
        h = 31 * h + width
        h = 31 * h + height
        h = 31 * h + alpha.contentHashCode()
        return h
    }
}

/** Flat ARGB_8888 pixel buffer shared across detection, recognition, and optional inpainting. */
class ArgbImage(
    val width: Int,
    val height: Int,
    val pixels: IntArray
) {
    init {
        require(width > 0 && height > 0 && pixels.size == width * height) {
            "ArgbImage size mismatch: ${pixels.size} vs ${width}x${height}"
        }
    }

    companion object {
        fun fromAndroidBitmap(bitmap: Bitmap): ArgbImage {
            val readable = if (bitmap.config == Bitmap.Config.ARGB_8888) {
                bitmap
            } else {
                bitmap.copy(Bitmap.Config.ARGB_8888, false)
            }
            try {
                val pixels = IntArray(readable.width * readable.height)
                readable.getPixels(pixels, 0, readable.width, 0, 0, readable.width, readable.height)
                return ArgbImage(readable.width, readable.height, pixels)
            } finally {
                if (readable !== bitmap) readable.recycle()
            }
        }
    }
}

data class DetectorBubbleHint(
    val id: Int,
    val bounds: PixelBox,
    val confidence: Float
)

data class DetectorLineHint(
    val bounds: PixelBox,
    val orientation: TextOrientation = TextOrientation.UNKNOWN,
    val confidence: Float = 1f,
    val bubbleId: Int? = null,
    val glyphMask: Mask2D? = null
)

data class ComicDetectorHints(
    val bubbles: List<DetectorBubbleHint> = emptyList(),
    val lines: List<DetectorLineHint> = emptyList()
)

data class RecognizedLine(
    val text: String,
    val bounds: PixelBox,
    val confidence: Float,
    val orientation: TextOrientation,
    val bubbleId: Int? = null,
    val glyphMask: Mask2D? = null
)

data class RecognizedBubble(
    val id: Int,
    val mergedText: String,
    val bounds: PixelBox,
    val orientation: TextOrientation,
    val lines: List<RecognizedLine>,
    val confidence: Float,
    val detectorGlyphMask: Mask2D? = null
)

data class MangaOcrResult(
    val bubbles: List<RecognizedBubble>,
    val rawLines: List<RecognizedLine>,
    val telemetry: com.mangaocr.diagnostics.B2FrameTelemetry? = null
)
