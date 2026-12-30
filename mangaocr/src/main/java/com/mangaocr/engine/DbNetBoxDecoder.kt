package com.mangaocr.engine

/**
 * 零 OpenCV 纯 Kotlin DBNet 概率图解码器：
 * 对 `[1, 1, H, W]`（如 PP-OCRv5_det_mobile）概率图做 8-连通域分析、均值置信度过滤与 DBNet 经典外扩，
 * 同时直接把原始概率图透传为 `textMaskProb`，供下游气泡底色保护与像素级字形擦除复用。
 */
object DbNetBoxDecoder {
    private const val MIN_COMPONENT_AREA = 12
    private const val MIN_COMPONENT_SIDE = 4
    private const val MAX_BOXES = 256

    fun decode(
        probMap: FloatArray,
        width: Int,
        height: Int,
        binThreshold: Float = 0.30f,
        boxThreshold: Float = 0.45f,
        unclipRatio: Float = 1.6f
    ): DetectorTensorOutput {
        require(width > 0 && height > 0 && probMap.size >= width * height)
        val total = width * height
        val visited = BooleanArray(total)
        val queue = IntArray(minOf(total, 65536))

        val lefts = FloatArray(MAX_BOXES)
        val tops = FloatArray(MAX_BOXES)
        val rights = FloatArray(MAX_BOXES)
        val bottoms = FloatArray(MAX_BOXES)
        val scores = FloatArray(MAX_BOXES)
        val classIds = IntArray(MAX_BOXES)
        var count = 0

        for (startIdx in 0 until total) {
            if (visited[startIdx] || probMap[startIdx] <= binThreshold) continue
            if (count >= MAX_BOXES) break

            var head = 0
            var tail = 0
            visited[startIdx] = true
            queue[tail++] = startIdx

            var minX = startIdx % width
            var maxX = minX
            var minY = startIdx / width
            var maxY = minY
            var area = 0
            var probSum = 0.0

            while (head < tail) {
                val idx = queue[head++]
                val x = idx % width
                val y = idx / width
                area++
                probSum += probMap[idx].coerceIn(0f, 1f).toDouble()
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y

                val y0 = maxOf(0, y - 1)
                val y1 = minOf(height - 1, y + 1)
                val x0 = maxOf(0, x - 1)
                val x1 = minOf(width - 1, x + 1)
                for (ny in y0..y1) {
                    val rowOff = ny * width
                    for (nx in x0..x1) {
                        val nIdx = rowOff + nx
                        if (!visited[nIdx] && probMap[nIdx] > binThreshold) {
                            visited[nIdx] = true
                            if (tail < queue.size) {
                                queue[tail++] = nIdx
                            }
                        }
                    }
                }
            }

            val bw = maxX - minX + 1
            val bh = maxY - minY + 1
            if (area < MIN_COMPONENT_AREA || bw < MIN_COMPONENT_SIDE || bh < MIN_COMPONENT_SIDE) continue
            val meanScore = (probSum / area).toFloat()
            if (meanScore < boxThreshold) continue

            val perim = 2.0 * (bw + bh)
            val dist = (unclipRatio * area / maxOf(perim, 1.0)).toFloat()
            val x1 = (minX - dist).coerceIn(0f, width.toFloat())
            val y1 = (minY - dist).coerceIn(0f, height.toFloat())
            val x2 = (maxX + 1 + dist).coerceIn(0f, width.toFloat())
            val y2 = (maxY + 1 + dist).coerceIn(0f, height.toFloat())
            if (x2 - x1 < 4f || y2 - y1 < 4f) continue

            lefts[count] = x1
            tops[count] = y1
            rights[count] = x2
            bottoms[count] = y2
            scores[count] = meanScore
            classIds[count] = 0
            count++
        }

        return DetectorTensorOutput(
            lefts = lefts.copyOf(count),
            tops = tops.copyOf(count),
            rights = rights.copyOf(count),
            bottoms = bottoms.copyOf(count),
            scores = scores.copyOf(count),
            classIds = classIds.copyOf(count),
            count = count,
            textMaskProb = probMap,
            maskWidth = width,
            maskHeight = height
        )
    }
}
