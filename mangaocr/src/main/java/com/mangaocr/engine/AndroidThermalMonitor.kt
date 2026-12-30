package com.mangaocr.engine

import android.content.Context
import android.os.Build
import android.os.PowerManager

class AndroidThermalMonitor(context: Context) : ThermalTierProvider {
    private val power = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        context.applicationContext?.getSystemService(PowerManager::class.java)
    } else null

    override fun currentTier(): ThermalTier {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q || power == null) return ThermalTier.NORMAL
        return try {
            mapAndroidThermalStatus(power.currentThermalStatus)
        } catch (_: RuntimeException) {
            ThermalTier.NORMAL
        }
    }

    companion object {
        internal fun mapAndroidThermalStatus(status: Int): ThermalTier = when (status) {
            PowerManager.THERMAL_STATUS_MODERATE -> ThermalTier.MODERATE
            PowerManager.THERMAL_STATUS_SEVERE,
            PowerManager.THERMAL_STATUS_CRITICAL,
            PowerManager.THERMAL_STATUS_EMERGENCY,
            PowerManager.THERMAL_STATUS_SHUTDOWN -> ThermalTier.CRITICAL
            else -> ThermalTier.NORMAL
        }
    }
}
