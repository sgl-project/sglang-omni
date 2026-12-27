package org.sglang.voxt

import android.content.ClipData
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.util.Log
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.core.content.FileProvider
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.time.Instant
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

internal enum class Export(val extension: String) {
    TEXT("txt"), MARKDOWN("md"), JSON("json"), CSV("csv"), RECORDING("wav"), SETTINGS("json"), LIBRARY("voxtlibrary"),
}

internal fun export_history(entries: List<Entry>, format: Export, cleaned: Boolean = true,
    raw: Boolean = (format == Export.JSON || format == Export.CSV) && entries.none { it.feature == Feature.SUMMARY }): String {
    require(cleaned || raw)
    fun csv(value: String): String {
        val text = if (value.trimStart().firstOrNull() in listOf('=', '+', '-', '@', '\t', '\r')) "'$value" else value
        return "\"${text.replace("\"", "\"\"")}\""
    }
    fun body(entry: Entry): String = listOfNotNull(entry.title.takeIf { cleaned && it.isNotBlank() },
        entry.summary_source().takeIf { cleaned }, entry.original.takeIf { raw }).joinToString("\n\n")
    return when (format) {
        Export.JSON -> JSONArray(entries.map { entry ->
            JSONObject().put("created", Instant.ofEpochMilli(entry.created)).put("feature", entry.feature.name)
                .apply {
                    if (cleaned) put("text", entry.text).put("notes", entry.notes).put("title", entry.title)
                    if (raw) put("original", entry.original).put("instruction", entry.instruction)
                }
                .put("seconds", entry.duration_seconds).put("model", entry.model).put("target", entry.target)
        }).toString(2)
        Export.CSV -> {
            val header = listOfNotNull("created", "feature", "seconds", "text".takeIf { cleaned }, "original".takeIf { raw },
                "instruction".takeIf { raw }, "notes".takeIf { cleaned }, "title".takeIf { cleaned })
            header.joinToString(",") + "\r\n" + entries.joinToString("\r\n") { entry ->
                listOfNotNull(Instant.ofEpochMilli(entry.created).toString(), entry.feature.name, entry.duration_seconds.toString(),
                    entry.text.takeIf { cleaned }, entry.original.takeIf { raw }, entry.instruction.takeIf { raw }, entry.notes.takeIf { cleaned },
                    entry.title.takeIf { cleaned })
                    .joinToString(",") { csv(it) }
            }
        }
        Export.MARKDOWN -> entries.joinToString("\n\n") { entry ->
            "## ${Instant.ofEpochMilli(entry.created)} · ${entry.feature.name}\n\n${body(entry)}"
        }
        Export.TEXT -> entries.joinToString("\n\n", transform = ::body)
        else -> error("Not a history format")
    }
}

internal data class HistorySelection(val format: Export, val cleaned: Boolean, val raw: Boolean, val audio: Boolean) {
    fun write(entries: List<Entry>, output: OutputStream, recording: (String) -> InputStream) {
        val completed = entries.filterNot { it.unfinished }
        val text = if ((cleaned || raw) && completed.isNotEmpty()) export_history(completed, format, cleaned, raw) else null
        if (!audio) {
            output.write(requireNotNull(text).toByteArray())
        } else {
            require(entries.any { it.audio.isNotEmpty() })
            ZipOutputStream(output).use { archive ->
                if (text != null) {
                    archive.putNextEntry(ZipEntry("Voxt.${format.extension}"))
                    archive.write(text.toByteArray())
                    archive.closeEntry()
                }
                for ((index, entry) in entries.withIndex()) {
                    if (entry.audio.isBlank()) continue
                    archive.putNextEntry(ZipEntry("${index + 1}-${entry.created}-${entry.feature.name}.wav"))
                    recording(entry.audio).use { it.copyTo(archive) }
                    archive.closeEntry()
                }
            }
        }
    }
}

@Composable
internal fun HistoryExport(app: Voxt, entries: List<Entry>, dismiss: () -> Unit) {
    val context = LocalContext.current
    val ids = rememberSaveable { entries.map { it.id }.toTypedArray() }
    val history by app.history.entries.collectAsState()
    val selected = remember(history, ids) {
        val selected_ids = ids.toSet()
        history.filter { it.id in selected_ids }
    }
    val with_audio = selected.count { it.audio.isNotEmpty() }
    val with_text = selected.any { !it.unfinished }
    val with_original = selected.any { !it.unfinished && (it.feature != Feature.SUMMARY || it.original.isNotBlank()) }
    var cleaned by rememberSaveable { mutableStateOf(with_text) }
    var raw by rememberSaveable { mutableStateOf(false) }
    var audio by rememberSaveable { mutableStateOf(false) }
    var format by rememberSaveable { mutableStateOf(Export.MARKDOWN) }
    var writing by remember { mutableStateOf(false) }
    val options = HistorySelection(format, cleaned && with_text, raw && with_original, audio && with_audio > 0)
    val create = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/octet-stream")) { uri ->
        if (uri != null) {
            writing = true
            app.scope.launch {
                try {
                    context.file_action(R.string.exported) {
                        withContext(Dispatchers.IO) {
                            check(selected.size == ids.size)
                            val stream = context.contentResolver.openOutputStream(uri, "wt") ?: throw IOException("Cannot write file")
                            stream.use { options.write(selected, it) { name -> app.history.audio(name).inputStream() } }
                        }
                        dismiss()
                    }
                } finally {
                    writing = false
                }
            }
        }
    }
    AlertDialog(onDismissRequest = { if (!writing) dismiss() }, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(R.string.export_history)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Caption(stringResource(R.string.selected_count, ids.size))
                Toggle("history.export.cleaned", R.string.cleaned_text, cleaned, enabled = !writing && with_text) { cleaned = it }
                Toggle("history.export.raw", R.string.raw_transcript, raw, enabled = !writing && with_original) { raw = it }
                Toggle("history.export.audio", R.string.export_audio, audio, enabled = !writing && with_audio > 0) { audio = it }
                Caption(stringResource(R.string.audio_export_hint, with_audio, ids.size))
                if (cleaned || raw) {
                    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())) {
                        for (choice in listOf(Export.MARKDOWN, Export.TEXT, Export.JSON, Export.CSV)) {
                            FilterChip(format == choice, { format = choice }, { Text(choice.extension.uppercase()) },
                                Modifier.testTag("history.export.${choice.name.lowercase()}"), enabled = !writing)
                        }
                    }
                }
                if (writing) Caption(stringResource(R.string.processing))
            }
        }, confirmButton = {
            TextButton({
                val extension = if (audio) "zip" else format.extension
                create.launch("Voxt-history-${System.currentTimeMillis()}.$extension")
            }, Modifier.testTag("history.export.share"), enabled = !writing && selected.size == ids.size && (options.cleaned || options.raw || options.audio)) {
                Text(stringResource(R.string.export_history))
            }
        }, dismissButton = { TextButton(dismiss, Modifier.testTag("dialog.cancel"), enabled = !writing) { Text(stringResource(R.string.cancel)) } })
}

internal suspend fun Context.file_action(success: Int? = null, block: suspend () -> Unit) {
    try {
        block()
        if (success != null) Toast.makeText(this, success, Toast.LENGTH_SHORT).show()
    } catch (cancelled: CancellationException) {
        throw cancelled
    } catch (failure: Exception) {
        Log.w("Voxt", "File operation failed (${failure.javaClass.simpleName})")
        Toast.makeText(this, R.string.file_error, Toast.LENGTH_LONG).show()
    }
}

internal suspend fun Context.share_file(extension: String, mime_type: String, recording: Entry? = null, write: (OutputStream) -> Unit) = file_action {
    var temporary: File? = null
    try {
        val uri = withContext(Dispatchers.IO) {
            val directory = if (recording == null) File(cacheDir, "insights") else voxt.history.sample_directory(recording.id)
            directory.mkdirs()
            val file = File.createTempFile("Voxt-", ".$extension", directory)
            temporary = file
            file.outputStream().use(write)
            FileProvider.getUriForFile(this@share_file, "$packageName.insights", file)
        }
        if (recording != null) check(recording in voxt.history.entries.value)
        val share = Intent(Intent.ACTION_SEND).setType(mime_type).putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        share.clipData = ClipData.newUri(contentResolver, "Voxt", uri)
        startActivity(Intent.createChooser(share, getString(R.string.share)))
        temporary = null
    } finally {
        temporary?.delete()
    }
}

@Composable
internal fun remember_export(entries: List<Entry> = emptyList()): (Export) -> Unit {
    val context = LocalContext.current
    val app = context.voxt
    val scope = rememberCoroutineScope()
    var selected by rememberSaveable { mutableStateOf(Export.TEXT) }
    var ids by rememberSaveable { mutableStateOf(emptyArray<String>()) }
    val create = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/octet-stream")) { uri ->
        if (uri != null) {
            val format = selected
            val selected_ids = ids.toSet()
            val export = (entries + app.history.entries.value).distinctBy { it.id }.filter { it.id in selected_ids }
            scope.launch {
                context.file_action(R.string.exported) {
                    withContext(Dispatchers.IO) {
                        if (format != Export.SETTINGS && format != Export.LIBRARY) require(export.isNotEmpty())
                        val stream = context.contentResolver.openOutputStream(uri, "wt") ?: throw IOException("Cannot write file")
                        stream.use { output ->
                            when (format) {
                                Export.LIBRARY -> context.write_library(app.preferences.value, output)
                                Export.SETTINGS -> output.write(app.preferences.value.encode(include_provider = false).toString(2).toByteArray())
                                Export.RECORDING -> app.history.audio(export.single().audio).inputStream().use { it.copyTo(output) }
                                else -> output.write(export_history(export, format).toByteArray())
                            }
                        }
                    }
                }
            }
        }
    }
    return { format ->
        selected = format
        ids = entries.map { it.id }.toTypedArray()
        val name = if (format == Export.SETTINGS || format == Export.LIBRARY) "writing" else "history"
        create.launch("Voxt-$name-${System.currentTimeMillis()}.${format.extension}")
    }
}

@Composable
internal fun ImportSettings(app: Voxt) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var incoming by remember { mutableStateOf<ImportedSettings?>(null) }
    val open = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) scope.launch {
            context.file_action {
                incoming = withContext(Dispatchers.IO) {
                    val input = context.contentResolver.openInputStream(uri) ?: throw IOException("Cannot open file")
                    input.use { context.read_writing_file(it, app.preferences.value) }
                }
            }
        }
    }
    Line(stringResource(R.string.import_settings), modifier = Modifier.testTag("settings.import")) { open.launch(arrayOf("*/*")) }
    incoming?.let { file ->
        val settings = remember(file) { read_preferences(file.writing, app.preferences.value) }
        val message = if (file.merge) R.string.merge_confirm else R.string.import_confirm
        val disclosure = if (settings.speech_context.isNotBlank() || settings.cleanup_rules.isNotBlank()) "\n\n" + context.getString(R.string.import_rules) else ""
        Confirm(context.getString(message, settings.words.distinctBy { it.written }.size, settings.snippets.size) + disclosure, R.string.confirm, { incoming = null }) {
            app.save(read_preferences(file.writing, app.preferences.value))
            Toast.makeText(context, R.string.imported, Toast.LENGTH_SHORT).show()
        }
    }
}
