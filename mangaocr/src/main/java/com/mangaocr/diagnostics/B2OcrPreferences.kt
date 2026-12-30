package com.mangaocr.diagnostics

import android.content.Context
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import java.net.URI
import java.net.URISyntaxException

data class B2OcrSettings(val enabled: Boolean = true, val manifestUrl: String = "")

object B2OcrPreferences {
    private const val KEY_ENABLED = "enabled"
    private const val KEY_MANIFEST_URL = "manifest_url"

    private fun preferences(context: Context) =
        context.getSharedPreferences("b2_ocr_prefs", Context.MODE_PRIVATE)

    fun load(context: Context): B2OcrSettings = B2OcrSettings(
        enabled = isEnabled(context),
        manifestUrl = getManifestUrl(context)
    )

    fun save(context: Context, settings: B2OcrSettings) {
        preferences(context).edit()
            .putBoolean(KEY_ENABLED, settings.enabled)
            .putString(KEY_MANIFEST_URL, validateManifestUrl(settings.manifestUrl).orEmpty())
            .apply()
    }

    fun isEnabled(context: Context): Boolean =
        preferences(context).getBoolean(KEY_ENABLED, true)

    fun setEnabled(context: Context, enabled: Boolean) {
        preferences(context).edit().putBoolean(KEY_ENABLED, enabled).apply()
    }

    fun getManifestUrl(context: Context): String =
        preferences(context).getString(KEY_MANIFEST_URL, "").orEmpty()

    fun setManifestUrl(context: Context, url: String) {
        preferences(context).edit()
            .putString(KEY_MANIFEST_URL, validateManifestUrl(url).orEmpty())
            .apply()
    }

    fun validateManifestUrl(raw: String): String? {
        val url = raw.trim()
        if (url.isEmpty()) return null
        // OkHttp can interpret a path as the host when the authority is missing.
        val uri = try {
            URI(url)
        } catch (_: URISyntaxException) {
            return null
        }
        if (uri.rawAuthority.isNullOrBlank()) return null
        if (!uri.scheme.equals("https", true) && !uri.scheme.equals("http", true)) return null
        val parsed = url.toHttpUrlOrNull() ?: return null
        return url.takeIf { parsed.host.isNotBlank() }
    }
}
