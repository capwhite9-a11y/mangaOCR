package com.mangaocr.engine

import java.io.Closeable
import java.io.File
import java.lang.reflect.InvocationTargetException
import java.nio.FloatBuffer

data class OrtRuntimeStatus(val available: Boolean, val version: String? = null, val detail: String = "")

data class OrtFloatTensorResult(val data: FloatArray, val shape: LongArray)

// Initializing the shared environment also checks that the JNI library can load.
private fun environment(): Any = checkNotNull(
    Class.forName("ai.onnxruntime.OrtEnvironment").getMethod("getEnvironment").invoke(null)
)

object OrtRuntimeProbe {
    fun inspect(): OrtRuntimeStatus = runCatching {
        val env = environment()
        val version = runCatching { env.javaClass.getMethod("getVersion").invoke(env) as? String }
            .getOrNull() ?: env.javaClass.`package`?.implementationVersion
        OrtRuntimeStatus(true, version)
    }.getOrElse {
        val cause = it.cause ?: it
        OrtRuntimeStatus(false, detail = cause.message ?: cause.javaClass.name)
    }
}

class OrtReflectionSession private constructor(
    private val env: Any,
    private val options: AutoCloseable,
    private val session: AutoCloseable
) : Closeable {
    private var closed = false

    companion object {
        fun open(modelFile: File, intraOpThreads: Int = 4, useNnapi: Boolean = false): OrtReflectionSession {
            require(intraOpThreads > 0)
            try {
                val env = environment()
                check(modelFile.isFile) { "Missing ORT model: $modelFile" }
                val type = Class.forName("ai.onnxruntime.OrtSession\$SessionOptions")
                val options = type.getConstructor().newInstance() as AutoCloseable
                try {
                    type.getMethod("setIntraOpNumThreads", Integer.TYPE).invoke(options, intraOpThreads)
                    // Optional APIs vary between ORT builds. CPU execution remains the default.
                    runCatching {
                        val level = Class.forName(type.name + "\$OptLevel")
                        type.getMethod("setOptimizationLevel", level)
                            .invoke(options, level.getField("ALL_OPT").get(null))
                    }
                    if (useNnapi) runCatching { type.getMethod("addNnapi").invoke(options) }
                    val session = env.javaClass.getMethod("createSession", String::class.java, type)
                        .invoke(env, modelFile.absolutePath, options) as AutoCloseable
                    return OrtReflectionSession(env, options, session)
                } catch (failure: Throwable) {
                    runCatching { options.close() }.exceptionOrNull()?.let(failure::addSuppressed)
                    throw failure
                }
            } catch (e: LinkageError) {
                throw IllegalStateException("ORT native runtime unavailable", e)
            } catch (e: ReflectiveOperationException) {
                val cause = (e as? InvocationTargetException)?.targetException ?: e
                throw IllegalStateException("Cannot open ORT session: ${cause.message}", cause)
            }
        }
    }

    // Serialize inference with close so native handles stay valid until all copies finish.
    @Synchronized
    fun runSingleFloatInput(
        inputData: FloatArray,
        inputShape: LongArray,
        inputName: String? = null
    ): List<OrtFloatTensorResult> {
        check(!closed) { "ORT session is closed" }
        try {
            val type = session.javaClass
            val name = inputName ?: (type.getMethod("getInputNames").invoke(session) as Set<*>)
                .singleOrNull() as? String ?: error("Specify the model input name")
            val create = Class.forName("ai.onnxruntime.OnnxTensor").getMethod(
                "createTensor", env.javaClass, FloatBuffer::class.java, LongArray::class.java
            )
            val tensor = create.invoke(null, env, FloatBuffer.wrap(inputData), inputShape) as AutoCloseable
            return tensor.use {
                val result = type.getMethod("run", Map::class.java)
                    .invoke(session, mapOf(name to tensor)) as AutoCloseable
                result.use {
                    val count = result.javaClass.getMethod("size").invoke(result) as Int
                    val get = result.javaClass.getMethod("get", Integer.TYPE)
                    List(count) { index -> copyOutput(checkNotNull(get.invoke(result, index))) }
                }
            }
        } catch (e: InvocationTargetException) {
            val cause = e.targetException ?: e
            throw IllegalStateException("ORT run failed: ${cause.javaClass.simpleName}: ${cause.message}", cause)
        }
    }

    private fun copyOutput(output: Any): OrtFloatTensorResult {
        val info = checkNotNull(output.javaClass.getMethod("getInfo").invoke(output))
        val shape = info.javaClass.getMethod("getShape").invoke(info) as LongArray
        val buffer = output.javaClass.getMethod("getFloatBuffer").invoke(output) as? FloatBuffer
            ?: error("Expected a floating-point tensor")
        val data = FloatArray(buffer.remaining())
        buffer.get(data)
        return OrtFloatTensorResult(data, shape.copyOf())
    }

    @Synchronized
    override fun close() {
        if (closed) return
        closed = true
        // SessionOptions owns resources referenced by the session.
        options.use { session.close() }
    }
}
