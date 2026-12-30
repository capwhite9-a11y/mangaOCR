package com.mangaocr.engine

import com.mangaocr.model.ComicDetectorHints
import com.mangaocr.model.DetectorBubbleHint
import com.mangaocr.model.Mask2D
import com.mangaocr.model.OcrScript
import com.mangaocr.model.PixelBox
import com.mangaocr.model.RecognizedBubble
import com.mangaocr.model.RecognizedLine
import com.mangaocr.model.TextOrientation

/**
 * 独立漫画阅读序分组器：
 * - 优先使用检测器高置信度气泡归属（置信度 >= 0.75 且覆盖率 >= 60%）；
 * - 无气泡提示时，按列宽/行高比例与邻接距离自动聚合同气泡内的竖排多列或横排多行；
 * - 竖排气泡内严格按从右到左、列内从上到下排序，横排按从上到下、从左到右排序；
 * - 按全局坐标取逐像素最大值合成区域级 `detectorGlyphMask`，便于下游原位擦字与底色保护。
 */
object ReadingOrderGrouper {

    private const val BUBBLE_CONF_THRESHOLD = 0.75f
    private const val BUBBLE_COVERAGE_THRESHOLD = 0.60f

    fun group(
        lines: List<RecognizedLine>,
        script: OcrScript,
        detectorHints: ComicDetectorHints = ComicDetectorHints()
    ): List<RecognizedBubble> {
        if (lines.isEmpty()) return emptyList()
        val highConfBubbles = detectorHints.bubbles.filter { it.confidence >= BUBBLE_CONF_THRESHOLD }
        val resolvedBubbleIds = lines.map { line ->
            line.bubbleId ?: findBubbleOwner(line.bounds, highConfBubbles)
        }

        val n = lines.size
        val parent = IntArray(n) { it }
        fun find(i: Int): Int {
            var x = i
            while (parent[x] != x) {
                parent[x] = parent[parent[x]]
                x = parent[x]
            }
            return x
        }
        fun union(a: Int, b: Int) {
            val ra = find(a)
            val rb = find(b)
            if (ra != rb) parent[rb] = ra
        }

        for (i in 0 until n) {
            for (j in i + 1 until n) {
                val bi = resolvedBubbleIds[i]
                val bj = resolvedBubbleIds[j]
                if (bi != null && bj != null) {
                    if (bi == bj) union(i, j)
                    continue
                }
                if (bi != null || bj != null) continue
                if (shouldCluster(lines[i], lines[j], script)) {
                    union(i, j)
                }
            }
        }

        val clusters = linkedMapOf<Int, MutableList<RecognizedLine>>()
        for (i in 0 until n) {
            clusters.getOrPut(find(i)) { mutableListOf() }.add(lines[i])
        }

        val verticalScript = script == OcrScript.JAPANESE || script == OcrScript.CHINESE
        val bubbles = clusters.values.map { members ->
            val verticalCount = members.count { inferOrientation(it) == TextOrientation.VERTICAL }
            val orientation = when {
                verticalScript && verticalCount > members.size / 2 -> TextOrientation.VERTICAL
                verticalCount == members.size -> TextOrientation.VERTICAL
                else -> TextOrientation.HORIZONTAL
            }
            val ordered = if (orientation == TextOrientation.VERTICAL) {
                members.sortedWith(compareByDescending<RecognizedLine> { it.bounds.centerX }.thenBy { it.bounds.top })
            } else {
                members.sortedWith(compareBy<RecognizedLine> { it.bounds.top }.thenBy { it.bounds.left })
            }
            val mergedBounds = ordered.map { it.bounds }.reduce { acc, b -> acc.union(b) }
            val mergedText = joinLines(ordered, script, orientation)
            val meanConf = ordered.sumOf { it.confidence.toDouble() }.toFloat() / ordered.size
            val fusedMask = fuseMasks(ordered.mapNotNull { it.glyphMask }, mergedBounds)
            RecognizedBubble(
                id = 0,
                mergedText = mergedText,
                bounds = mergedBounds,
                orientation = orientation,
                lines = ordered,
                confidence = meanConf,
                detectorGlyphMask = fusedMask
            )
        }

        val sortedBubbles = if (verticalScript) {
            // 日/中漫阅读顺序：总体从上到下分层，同层从右到左
            bubbles.sortedWith(compareBy<RecognizedBubble> { it.bounds.top / 220 }.thenByDescending { it.bounds.right })
        } else {
            bubbles.sortedWith(compareBy<RecognizedBubble> { it.bounds.top }.thenBy { it.bounds.left })
        }
        return sortedBubbles.mapIndexed { idx, bubble -> bubble.copy(id = idx) }
    }

    internal fun inferOrientation(line: RecognizedLine): TextOrientation {
        if (line.orientation != TextOrientation.UNKNOWN) return line.orientation
        return if (line.bounds.height > line.bounds.width * 1.45f) {
            TextOrientation.VERTICAL
        } else {
            TextOrientation.HORIZONTAL
        }
    }

    private fun findBubbleOwner(box: PixelBox, bubbles: List<DetectorBubbleHint>): Int? {
        val area = box.width.toLong() * box.height
        if (area <= 0L) return null
        var bestId: Int? = null
        var bestRatio = 0f
        for (b in bubbles) {
            val inter = box.intersect(b.bounds) ?: continue
            val ratio = (inter.width.toLong() * inter.height).toFloat() / area.toFloat()
            if (ratio >= BUBBLE_COVERAGE_THRESHOLD && ratio > bestRatio) {
                bestRatio = ratio
                bestId = b.id
            }
        }
        return bestId
    }

    private fun shouldCluster(a: RecognizedLine, b: RecognizedLine, script: OcrScript): Boolean {
        val oa = inferOrientation(a)
        val ob = inferOrientation(b)
        if (oa != ob) return false
        val ba = a.bounds
        val bb = b.bounds
        return if (oa == TextOrientation.VERTICAL) {
            val refW = maxOf(ba.width, bb.width).coerceAtLeast(12)
            val gapX = maxOf(ba.left - bb.right, bb.left - ba.right, 0)
            val overlapY = minOf(ba.bottom, bb.bottom) - maxOf(ba.top, bb.top)
            val minH = minOf(ba.height, bb.height).coerceAtLeast(1)
            gapX <= (refW * 1.6f).toInt() && overlapY >= (minH * 0.30f).toInt()
        } else {
            val refH = maxOf(ba.height, bb.height).coerceAtLeast(12)
            val gapY = maxOf(ba.top - bb.bottom, bb.top - ba.bottom, 0)
            val overlapX = minOf(ba.right, bb.right) - maxOf(ba.left, bb.left)
            val minW = minOf(ba.width, bb.width).coerceAtLeast(1)
            val maxGapY = if (script == OcrScript.KOREAN) (refH * 1.4f).toInt() else (refH * 1.2f).toInt()
            gapY <= maxGapY && overlapX >= (minW * 0.25f).toInt()
        }
    }

    private fun joinLines(
        lines: List<RecognizedLine>,
        script: OcrScript,
        orientation: TextOrientation
    ): String {
        val cleaned = lines.map { it.text.trim() }.filter { it.isNotEmpty() }
        if (cleaned.isEmpty()) return ""
        return when {
            script == OcrScript.LATIN || script == OcrScript.KOREAN -> cleaned.joinToString(" ")
            orientation == TextOrientation.VERTICAL -> cleaned.joinToString("")
            else -> cleaned.joinToString("")
        }
    }

    internal fun fuseMasks(masks: List<Mask2D>, targetBounds: PixelBox): Mask2D? {
        if (masks.isEmpty() || targetBounds.isEmpty) return null
        val out = ByteArray(targetBounds.width * targetBounds.height)
        for (m in masks) {
            val inter = targetBounds.intersect(PixelBox(m.originX, m.originY, m.originX + m.width, m.originY + m.height))
                ?: continue
            for (y in inter.top until inter.bottom) {
                val srcRow = (y - m.originY) * m.width
                val dstRow = (y - targetBounds.top) * targetBounds.width
                for (x in inter.left until inter.right) {
                    val s = m.alpha[srcRow + (x - m.originX)].toInt() and 0xFF
                    val dIdx = dstRow + (x - targetBounds.left)
                    val cur = out[dIdx].toInt() and 0xFF
                    if (s > cur) out[dIdx] = s.toByte()
                }
            }
        }
        return Mask2D(targetBounds.left, targetBounds.top, targetBounds.width, targetBounds.height, out)
    }
}
