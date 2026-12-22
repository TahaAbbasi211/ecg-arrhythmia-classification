package com.tahaabbasi.ecgarrhythmia

import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.pdf.PdfDocument
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayOutputStream

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "biovanta/research")
            .setMethodCallHandler { call, result ->
                if (call.method != "pdf") {
                    result.notImplemented()
                    return@setMethodCallHandler
                }
                try {
                    val lines = requireNotNull(call.argument<List<String>>("lines"))
                    val trace = requireNotNull(call.argument<List<Double>>("trace"))
                    val rtl = call.argument<Boolean>("rtl") == true
                    val doc = PdfDocument()
                    val bytes = ByteArrayOutputStream()
                    try {
                        val page = doc.startPage(PdfDocument.PageInfo.Builder(595, 842, 1).create())
                        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
                        paint.color = Color.rgb(21, 61, 76)
                        paint.textAlign = if (rtl) Paint.Align.RIGHT else Paint.Align.LEFT
                        lines.forEachIndexed { i, line ->
                            paint.textSize = if (i == 0) 20f else 15f
                            page.canvas.drawText(line, if (rtl) 555f else 40f, 65f + i * 36, paint)
                        }
                        val scale = trace.maxOfOrNull { kotlin.math.abs(it) }?.coerceAtLeast(1e-8) ?: 1.0
                        paint.style = Paint.Style.STROKE
                        paint.color = Color.rgb(9, 119, 112)
                        paint.strokeWidth = 0.75f
                        trace.chunked(720).forEachIndexed { row, strip ->
                            val path = Path()
                            strip.forEachIndexed { j, v ->
                                val y = 390f + row * 104 - (v / scale * 48).toFloat()
                                if (j == 0) path.moveTo(40f, y) else path.lineTo(40f + 515f * j / 719, y)
                            }
                            page.canvas.drawPath(path, paint)
                        }
                        doc.finishPage(page)
                        doc.writeTo(bytes)
                    } finally {
                        doc.close()
                    }
                    result.success(bytes.toByteArray())
                } catch (e: Exception) {
                    result.error("pdf", e.message, null)
                }
            }
    }
}
