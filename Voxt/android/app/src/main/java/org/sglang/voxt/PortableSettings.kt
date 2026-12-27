package org.sglang.voxt

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import androidx.core.database.sqlite.transaction
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.util.UUID

private const val MAX_LIBRARY_BYTES = 32 * 1024 * 1024
private const val MAX_TERMS = 1000
private const val LIBRARY_VERSION = 14

private val spacing_codes = mapOf(Spacing.ORIGINAL to "off", Spacing.ENGLISH to "latin", Spacing.ALPHANUMERIC to "latin_and_digits")

internal fun Context.write_library(settings: Preferences, output: OutputStream) {
    val file = File.createTempFile("voxt-library-", ".db", cacheDir)
    try {
        assets.open("blank.voxtlibrary").use { input -> file.outputStream().use { input.copyTo(it) } }
        // The shared library schema rejects Android's locale metadata table.
        SQLiteDatabase.openDatabase(file.path, null, SQLiteDatabase.NO_LOCALIZED_COLLATORS).use { database ->
            check(database.version == LIBRARY_VERSION)
            val now = System.currentTimeMillis()
            val transcribe = JSONObject().put("enhance", settings.cleanup).put("cleanup", true)
                .put("structure", settings.paragraphs).put("chineseSpacing", spacing_codes.getValue(settings.spacing))
                .put("omitTrailingPeriod", settings.omit_period).put("prompt", settings.cleanup_prompt)
            val translate = JSONObject().put("target", settings.target).put("cleanup", settings.translation_cleanup).put("prompt", settings.translation_prompt)
            val rewrite = JSONObject().put("cleanup", settings.rewrite_cleanup).put("prompt", settings.rewrite_prompt)
            val features = JSONObject().put("transcribe", transcribe).put("translate", translate).put("rewrite", rewrite)
            val document = JSONObject().put("version", 8).put("features", features)
                .put("general", JSONObject().put("mainLanguage", settings.main_language).put("otherLanguages", JSONArray(settings.other_languages)))
                .put("dictionary", JSONObject().put("enabled", settings.vocabulary)
                    .put("speechContext", settings.speech_context).put("notes", settings.cleanup_rules))
            val snippets = JSONArray(settings.snippets.map { term ->
                JSONObject().put("id", UUID.randomUUID().toString()).put("trigger", term.spoken).put("text", term.written)
            })
            val documents = mapOf("settings:app" to document, "snippets:list" to JSONObject().put("snippets", snippets))
            database.transaction {
                for ((name, content) in documents) {
                    execSQL("INSERT INTO documents(key,doc,updated_at) VALUES(?,?,?)", arrayOf<Any>(name, content.toString(), now))
                }
                val terms = settings.words.groupBy { it.written.lowercase() }
                for ((index, group) in terms.values.withIndex()) {
                    val term = group.first().written
                    val aliases = group.map { it.spoken }.filter { it != term }
                    execSQL("INSERT INTO dictionary_terms(profile_id,id,term,aliases,created_at,updated_at) VALUES('default',?,?,?,?,?)",
                        arrayOf<Any>(UUID.randomUUID().toString(), term, JSONArray(aliases).toString(), now, now - index))
                }
            }
        }
        file.inputStream().use { it.copyTo(output) }
    } finally {
        SQLiteDatabase.deleteDatabase(file)
    }
}

internal data class ImportedSettings(val writing: JSONObject, val merge: Boolean)

internal fun Context.read_writing_file(input: InputStream, current: Preferences): ImportedSettings {
    val file = File.createTempFile("voxt-library-", ".db", cacheDir)
    try {
        file.outputStream().use { output ->
            val bytes = ByteArray(8192)
            var size = 0
            while (true) {
                val count = input.read(bytes)
                if (count < 0) break
                size += count
                require(size <= MAX_LIBRARY_BYTES)
                output.write(bytes, 0, count)
            }
        }
        val header = ByteArray(16)
        file.inputStream().use { it.read(header) }
        if (String(header, Charsets.US_ASCII) != "SQLite format 3\u0000") {
            val json = JSONObject(file.readText())
            read_preferences(json, current)
            return ImportedSettings(json, false)
        }
        val flags = SQLiteDatabase.OPEN_READONLY or SQLiteDatabase.NO_LOCALIZED_COLLATORS
        SQLiteDatabase.openDatabase(file.path, null, flags).use { database ->
            require(database.version in 1..LIBRARY_VERSION)
            database.execSQL("PRAGMA trusted_schema=OFF")
            val required = mutableSetOf("documents", "history", "dictionary_terms")
            if (database.version >= 11) required.add("dictionary_profiles")
            database.rawQuery("SELECT name FROM sqlite_master WHERE type='table' AND sql NOT LIKE 'CREATE VIRTUAL%'", null).use { cursor ->
                while (cursor.moveToNext()) required.remove(cursor.getString(0))
            }
            require(required.isEmpty())
            fun document(name: String): JSONObject? = database.rawQuery("SELECT doc FROM documents WHERE key=?", arrayOf(name)).use { cursor ->
                if (cursor.moveToFirst()) JSONObject(cursor.getString(0)) else null
            }
            val settings = requireNotNull(document("settings:app"))
            val features = settings.getJSONObject("features")
            val transcribe = features.getJSONObject("transcribe")
            val translate = features.getJSONObject("translate")
            val rewrite = features.optJSONObject("rewrite")
            val cleanup_prompt = transcribe.optString("prompt")
            val structure = transcribe.optBoolean("structure")
            val target = translate.optString("target").takeIf { it in translation_languages } ?: current.target
            val spacing = spacing_codes.entries.firstOrNull { it.value == transcribe.optString("chineseSpacing") }?.key ?: Spacing.ENGLISH
            val terms = current.words.associateByTo(linkedMapOf()) { it.spoken.lowercase() }
            val profile = if (database.version >= 11) " AND profile_id IN (SELECT id FROM dictionary_profiles WHERE active=1)" else ""
            database.rawQuery("SELECT term,aliases FROM dictionary_terms WHERE enabled=1$profile ORDER BY updated_at DESC LIMIT 1001", null).use { cursor ->
                require(cursor.count <= MAX_TERMS)
                while (cursor.moveToNext()) {
                    val written = cursor.getString(0).trim()
                    val aliases = JSONArray(cursor.getString(1))
                    require(aliases.length() <= MAX_TERMS && written.length in 1..100)
                    if (aliases.length() == 0) aliases.put(written)
                    for (index in 0 until aliases.length()) {
                        val spoken = aliases.getString(index).trim()
                        require(spoken.length in 1..100)
                        terms.putIfAbsent(spoken.lowercase(), Term(spoken, written))
                        require(terms.size <= MAX_TERMS)
                    }
                }
            }
            val snippets = current.snippets.associateByTo(linkedMapOf()) { it.spoken.trigger_key() }
            val incoming = document("snippets:list")?.getJSONArray("snippets") ?: JSONArray()
            require(incoming.length() <= MAX_TERMS)
            for (index in 0 until incoming.length()) {
                val snippet = incoming.getJSONObject(index)
                val trigger = snippet.getString("trigger").trim()
                val text = snippet.getString("text").trim()
                require(trigger.length in 1..100 && text.length in 1..MAX_SNIPPET_LENGTH)
                snippets[trigger.trigger_key()] = Term(trigger, text)
            }
            require(snippets.size <= MAX_TERMS)
            val dictionary = settings.getJSONObject("dictionary")
            val general = settings.optJSONObject("general")
            val primary = (general?.opt("mainLanguage") as? String)?.takeIf { it.isEmpty() || it in spoken_languages } ?: current.main_language
            val others = general?.optJSONArray("otherLanguages")?.let { list ->
                List(list.length(), list::optString).filter { it in spoken_languages }.distinct()
                    .takeIf { list.length() == 0 || it.isNotEmpty() }
            } ?: current.other_languages
            val context = dictionary.optString("speechContext").take(MAX_SPEECH_CONTEXT_CHARACTERS).ifBlank { current.speech_context }
            val rules = dictionary.optString("notes").take(MAX_CLEANUP_RULE_CHARACTERS).ifBlank { current.cleanup_rules }
            val imported = current.copy(
                main_language = primary, other_languages = others - primary,
                cleanup = transcribe.optBoolean("enhance") && (transcribe.optBoolean("cleanup") || structure || cleanup_prompt.isNotBlank()),
                translation_cleanup = translate.optBoolean("cleanup", current.translation_cleanup),
                rewrite_cleanup = rewrite?.optBoolean("cleanup", current.rewrite_cleanup) ?: current.rewrite_cleanup,
                paragraphs = structure, omit_period = transcribe.optBoolean("omitTrailingPeriod"), spacing = spacing, target = target,
                cleanup_prompt = cleanup_prompt.take(600), translation_prompt = translate.optString("prompt").take(600),
                rewrite_prompt = rewrite?.optString("prompt")?.take(600) ?: current.rewrite_prompt,
                vocabulary = dictionary.optBoolean("enabled", true), speech_context = context, cleanup_rules = rules,
                advanced_dictionary = current.advanced_dictionary || context.isNotBlank() || rules.isNotBlank(),
                words = terms.values.toList(), snippets = snippets.values.toList(),
            )
            return ImportedSettings(imported.encode(include_provider = false), true)
        }
    } finally {
        SQLiteDatabase.deleteDatabase(file)
    }
}
