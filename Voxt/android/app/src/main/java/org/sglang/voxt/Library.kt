package org.sglang.voxt

import android.app.Application
import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.net.Uri
import androidx.core.database.sqlite.transaction
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.UUID

internal enum class SpeechModel { SMALL, LARGE, SERVICE, SYSTEM;
    val local get() = this == SMALL || this == LARGE
}
internal enum class LanguageModel { SMALL, LARGE, SERVICE }

internal data class Preferences(
    val onboarded: Boolean = false,
    val show_features: Boolean = false,
    val save_history: Boolean = true,
    val save_audio: Boolean = false,
    val background_recording: Boolean = false,
    val allow_metered_downloads: Boolean = false,
    val use_model_mirror: Boolean = false,
    val reduce_memory: Boolean = false,
    val local_speakers: Boolean = false,
    val keyboard_history: Boolean = false,
    val cleanup: Boolean = true,
    val translation_cleanup: Boolean = true,
    val rewrite_cleanup: Boolean = true,
    val auto_summary: Boolean = true,
    val paragraphs: Boolean = true,
    val omit_period: Boolean = false,
    val spacing: Spacing = Spacing.ENGLISH,
    val target: String = "en",
    val main_language: String = "",
    val other_languages: List<String> = emptyList(),
    val speech_model: SpeechModel = SpeechModel.SMALL,
    val language_model: LanguageModel = LanguageModel.SMALL,
    val recording_model: SpeechModel? = null,
    val summary_model: LanguageModel? = null,
    val accounts: List<ServiceAccount> = emptyList(),
    val recent_speech: List<OnlineModel> = emptyList(),
    val recent_language: List<OnlineModel> = emptyList(),
    val connectors: List<Connector> = emptyList(),
    val speech_choice: OnlineModel? = null,
    val language_choice: OnlineModel? = null,
    val recording_choice: OnlineModel? = null,
    val summary_choice: OnlineModel? = null,
    val cleanup_prompt: String = "",
    val translation_prompt: String = "",
    val rewrite_prompt: String = "",
    val vocabulary: Boolean = true,
    val advanced_dictionary: Boolean = false,
    val speech_context: String = "",
    val cleanup_rules: String = "",
    val words: List<Term> = emptyList(),
    val snippets: List<Term> = emptyList(),
    val show_timings: Boolean = false,
    val developer: Boolean = false,
    val diagnostics: Boolean = false,
    val live_preview: Boolean = true,
    val early_cleanup: Boolean = false,
    val transcribe_system: String = "",
    val translate_system: String = "",
    val predicted_outputs: Boolean = false,
    val app_language: String = "",
)

internal fun Preferences.for_installed_models(offline_ready: Boolean): Preferences {
    if (offline_ready) return this
    // Older Lite builds could save download preferences before the user ever reached setup.
    return copy(onboarded = true, speech_model = if (!onboarded && speech_model == SpeechModel.SMALL) SpeechModel.SYSTEM else speech_model,
        cleanup = cleanup && language_model != LanguageModel.SMALL)
}

internal fun Preferences.for_session(feature: Feature, keyboard: Boolean = false): Preferences {
    if (keyboard) return this
    val speech = recording_model ?: speech_model
    val language = if (feature == Feature.SUMMARY) summary_model ?: language_model else language_model
    return copy(speech_model = speech, language_model = language,
        speech_choice = if (recording_model == SpeechModel.SERVICE) recording_choice else speech_choice,
        language_choice = if (feature == Feature.SUMMARY && summary_model == LanguageModel.SERVICE) summary_choice else language_choice)
}

internal fun Preferences.encode(include_provider: Boolean = true): JSONObject {
    fun entries(terms: List<Term>) = JSONArray(terms.map { JSONArray(listOf(it.spoken, it.written)) })
    val json = JSONObject().put("cleanup", cleanup).put("paragraphs", paragraphs)
        .put("translation_cleanup", translation_cleanup).put("rewrite_cleanup", rewrite_cleanup)
        .put("omit_period", omit_period).put("spacing", spacing.name).put("target", target)
        .put("main_language", main_language).put("other_languages", JSONArray(other_languages))
        .put("cleanup_prompt", cleanup_prompt).put("translation_prompt", translation_prompt).put("rewrite_prompt", rewrite_prompt)
        .put("vocabulary", vocabulary).put("words", entries(words)).put("snippets", entries(snippets))
        .put("advanced_dictionary", advanced_dictionary).put("speech_context", speech_context).put("cleanup_rules", cleanup_rules)
    if (include_provider) {
        json.put("onboarded", onboarded).put("save_history", save_history).put("save_audio", save_audio)
            .put("show_features", show_features)
            .put("background_recording", background_recording).put("reduce_memory", reduce_memory)
            .put("allow_metered_downloads", allow_metered_downloads)
            .put("use_model_mirror", use_model_mirror)
            .put("local_speakers", local_speakers)
            .put("auto_summary", auto_summary)
            .put("keyboard_history", keyboard_history).put("show_timings", show_timings)
            .put("developer", developer).put("diagnostics", diagnostics).put("live_preview", live_preview)
            .put("early_cleanup", early_cleanup)
            .put("transcribe_system", transcribe_system).put("translate_system", translate_system).put("predicted_outputs", predicted_outputs)
            .put("speech_model", speech_model.name).put("language_model", language_model.name)
            .put("recording_model", recording_model?.name).put("summary_model", summary_model?.name)
            .put("accounts", JSONArray(accounts.map(ServiceAccount::encode)))
            .put("recent_speech", JSONArray(recent_speech.map(OnlineModel::encode)))
            .put("recent_language", JSONArray(recent_language.map(OnlineModel::encode)))
            .put("connectors", JSONArray(connectors.map(Connector::encode)))
            .put("speech_choice", speech_choice?.encode()).put("language_choice", language_choice?.encode())
            .put("recording_choice", recording_choice?.encode()).put("summary_choice", summary_choice?.encode())
            .put("app_language", app_language)
    }
    return json
}

internal fun read_preferences(json: JSONObject, current: Preferences? = null): Preferences {
    fun terms(name: String): List<Term> {
        val array = json.optJSONArray(name) ?: return emptyList()
        require(array.length() <= 1000)
        return List(array.length()) { index ->
            val row = array.getJSONArray(index)
            val spoken = row.getString(0).trim()
            val written = row.getString(1).trim()
            val limit = if (name == "snippets") MAX_SNIPPET_LENGTH else 4000
            require(spoken.length in 1..100 && written.length in 1..limit)
            Term(spoken, written)
        }.distinctBy { it.spoken.lowercase() }
    }
    val developer = json.optBoolean("developer")
    val base = current ?: Preferences(
        onboarded = json.optBoolean("onboarded"), save_history = json.optBoolean("save_history", true),
        show_features = json.optBoolean("show_features", json.optBoolean("onboarded")),
        auto_summary = json.optBoolean("auto_summary", true),
        background_recording = json.optBoolean("background_recording"),
        allow_metered_downloads = json.optBoolean("allow_metered_downloads"),
        use_model_mirror = json.optBoolean("use_model_mirror"),
        reduce_memory = json.optBoolean("reduce_memory"),
        local_speakers = json.optBoolean("local_speakers"),
        save_audio = json.optBoolean("save_audio"), keyboard_history = json.optBoolean("keyboard_history"),
        show_timings = json.optBoolean("show_timings"), app_language = json.optString("app_language"),
        developer = developer, diagnostics = json.optBoolean("diagnostics") && developer,
        early_cleanup = developer && json.optBoolean("early_cleanup"),
        transcribe_system = if (developer) json.optString("transcribe_system").take(MAX_SYSTEM_CHARACTERS) else "",
        translate_system = if (developer) json.optString("translate_system").take(MAX_SYSTEM_CHARACTERS) else "",
        predicted_outputs = developer && json.optBoolean("predicted_outputs"),
        live_preview = json.optBoolean("live_preview", true),
        connectors = json.optJSONArray("connectors")?.let { saved -> List(saved.length()) { Connector.read(saved.getJSONObject(it)) } }.orEmpty(),
        speech_model = SpeechModel.valueOf(json.optString("speech_model", SpeechModel.SMALL.name)),
        language_model = LanguageModel.valueOf(json.optString("language_model", LanguageModel.SMALL.name)),
        recording_model = json.optString("recording_model").takeIf { it.isNotBlank() }?.let(SpeechModel::valueOf),
        summary_model = json.optString("summary_model").takeIf { it.isNotBlank() }?.let(LanguageModel::valueOf),
    ).read_accounts(json)
    if (current != null) require(json.has("words") && json.has("snippets") && json.has("target"))
    val primary = json.optString("main_language", base.main_language)
    require(primary.isEmpty() || primary in spoken_languages)
    val others = json.optJSONArray("other_languages")?.let { languages ->
        require(languages.length() <= spoken_languages.size)
        List(languages.length(), languages::getString).also { require(spoken_languages.containsAll(it)) }
    } ?: base.other_languages
    return base.copy(
        main_language = primary, other_languages = others.distinct() - primary,
        cleanup = json.optBoolean("cleanup", true), paragraphs = json.optBoolean("paragraphs", true),
        translation_cleanup = json.optBoolean("translation_cleanup", base.translation_cleanup),
        rewrite_cleanup = json.optBoolean("rewrite_cleanup", base.rewrite_cleanup),
        omit_period = json.optBoolean("omit_period"), vocabulary = json.optBoolean("vocabulary", true),
        advanced_dictionary = json.optBoolean("advanced_dictionary", base.advanced_dictionary),
        speech_context = json.optString("speech_context", base.speech_context).take(MAX_SPEECH_CONTEXT_CHARACTERS),
        cleanup_rules = json.optString("cleanup_rules", base.cleanup_rules).take(MAX_CLEANUP_RULE_CHARACTERS),
        spacing = Spacing.valueOf(json.optString("spacing", base.spacing.name)),
        target = json.optString("target", "en").also { require(it in translation_languages) },
        cleanup_prompt = json.optString("cleanup_prompt").take(600),
        translation_prompt = json.optString("translation_prompt").take(600),
        rewrite_prompt = json.optString("rewrite_prompt", base.rewrite_prompt).take(600),
        words = terms("words"), snippets = terms("snippets"),
    )
}

internal enum class TakeStatus { COMPLETE, CANCELLED, FAILED }

internal data class Entry(
    val id: String = UUID.randomUUID().toString(),
    val created: Long = System.currentTimeMillis(),
    val feature: Feature,
    val original: String,
    val text: String,
    val duration_seconds: Long = 0,
    val elapsed_ms: Long = 0,
    val audio: String = "",
    val notes: String = "",
    val instruction: String = "",
    val target: String = "en",
    val model: String = "",
    val status: TakeStatus = TakeStatus.COMPLETE,
    val summary: SummaryDetails = SummaryDetails(),
    val receipts: Map<String, String> = emptyMap(),
    val meeting: Meeting = Meeting(),
    val title: String = "",
    val spoken_input: Boolean = false,
) {
    val unfinished: Boolean get() = status != TakeStatus.COMPLETE
    val reason: Int get() = if (status == TakeStatus.CANCELLED) R.string.cancelled_take else R.string.failed_take
    val version: SummaryVersion get() = SummaryVersion(text, model, summary.template, instruction, title, elapsed_ms)
    val copy_text: String get() = if (title.isBlank()) text else "$title\n\n$text"
}

internal class History(context: Context, name: String = "history.db", private val directory: File = File(context.noBackupFilesDir, "takes")) :
    SQLiteOpenHelper(context, name, null, 8) {
    private val database = Dispatchers.IO.limitedParallelism(1)
    private val shared_files = File(context.cacheDir, "insights")
    val entries = MutableStateFlow<List<Entry>>(emptyList())
    val auto_saves = MutableStateFlow<Map<String, AutoSave>>(emptyMap())
    val archived = MutableStateFlow(VoiceInsights())

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE history (id TEXT PRIMARY KEY, created INTEGER, feature TEXT, original TEXT, result TEXT, seconds INTEGER, elapsed INTEGER, audio TEXT, notes TEXT, instruction TEXT, target TEXT, model TEXT, status TEXT NOT NULL DEFAULT 'COMPLETE', summary TEXT NOT NULL DEFAULT '', receipts TEXT NOT NULL DEFAULT '{}', meeting TEXT NOT NULL DEFAULT '', title TEXT NOT NULL DEFAULT '', spoken_input INTEGER NOT NULL DEFAULT 0)")
        create_counts(db)
    }

    private fun create_counts(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE archived_counts (sessions INTEGER, words INTEGER, seconds INTEGER, longest INTEGER)")
        db.execSQL("INSERT INTO archived_counts VALUES (0, 0, 0, 0)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) db.execSQL("ALTER TABLE history ADD COLUMN status TEXT NOT NULL DEFAULT 'COMPLETE'")
        if (oldVersion < 3) db.execSQL("ALTER TABLE history ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
        if (oldVersion < 4) create_counts(db)
        if (oldVersion < 5) db.execSQL("ALTER TABLE history ADD COLUMN receipts TEXT NOT NULL DEFAULT '{}'")
        if (oldVersion < 6) db.execSQL("ALTER TABLE history ADD COLUMN meeting TEXT NOT NULL DEFAULT ''")
        if (oldVersion < 7) db.execSQL("ALTER TABLE history ADD COLUMN title TEXT NOT NULL DEFAULT ''")
        if (oldVersion < 8) {
            db.execSQL("ALTER TABLE history ADD COLUMN spoken_input INTEGER NOT NULL DEFAULT 0")
            db.execSQL("UPDATE history SET spoken_input=1 WHERE seconds>0 OR audio!=''")
        }
    }

    fun sample_directory(id: String): File = File(shared_files, "sample-${Uri.encode(id)}")

    fun audio(name: String): File {
        require(name.matches(Regex("[0-9a-f-]{36}\\.wav")))
        return File(directory, name)
    }

    suspend fun refresh() = withContext(database) {
        load()
        val unavailable = entries.value.filter { it.audio.isNotEmpty() && audio(it.audio).length() <= 44 }
        if (unavailable.isNotEmpty()) {
            for (entry in unavailable) {
                writableDatabase.execSQL("UPDATE history SET audio='' WHERE id=?", arrayOf(entry.id))
            }
            load()
        }
        val referenced = entries.value.map { it.audio }.toSet()
        directory.listFiles()?.filter { it.name !in referenced && (it.name.endsWith(".wav") || it.name.endsWith(".part")) }?.forEach { it.delete() }
    }

    private fun load() {
        archived.value = readableDatabase.rawQuery("SELECT sessions, words, seconds, longest FROM archived_counts", null).use { cursor ->
            check(cursor.moveToFirst())
            VoiceInsights(cursor.getInt(0), cursor.getInt(1), cursor.getLong(2), cursor.getLong(3))
        }
        entries.value = readableDatabase.rawQuery("SELECT * FROM history ORDER BY created DESC, rowid DESC", null).use { cursor ->
            buildList {
                while (cursor.moveToNext()) {
                    val receipts = JSONObject(cursor.getString(14))
                    add(Entry(cursor.getString(0), cursor.getLong(1), Feature.valueOf(cursor.getString(2)),
                        cursor.getString(3), cursor.getString(4), cursor.getLong(5), cursor.getLong(6),
                        cursor.getString(7), cursor.getString(8), cursor.getString(9), cursor.getString(10), cursor.getString(11),
                        TakeStatus.valueOf(cursor.getString(12)), read_summary(cursor.getString(13)),
                        receipts.keys().asSequence().associateWith { receipts.getString(it) }, read_meeting(cursor.getString(15)), cursor.getString(16),
                        spoken_input = cursor.getInt(17) != 0))
                }
            }
        }
    }

    suspend fun insert(entry: Entry, recording: File? = null, expected_source: Entry? = null) = withContext(database) {
        if (expected_source != null && expected_source !in entries.value) return@withContext
        val saved = if (recording != null) entry.copy(audio = "${entry.id}.wav") else entry
        require(!entry.unfinished || recording != null)
        var copied = false
        try {
            if (recording != null) {
                directory.mkdirs()
                val destination = audio(saved.audio)
                require(!destination.exists() && recording.length() > 44)
                val staging = File(directory, "${entry.id}.part")
                try {
                    recording.copyTo(staging)
                    Files.move(staging.toPath(), destination.toPath(), StandardCopyOption.ATOMIC_MOVE)
                    copied = true
                } finally {
                    staging.delete()
                }
            }
            val values = ContentValues().apply {
                put("id", saved.id); put("created", saved.created); put("feature", saved.feature.name)
                put("original", saved.original); put("result", saved.text); put("seconds", saved.duration_seconds)
                put("elapsed", saved.elapsed_ms); put("audio", saved.audio); put("notes", saved.notes)
                put("instruction", saved.instruction); put("target", saved.target); put("model", saved.model)
                put("status", saved.status.name)
                put("title", saved.title)
                put("spoken_input", saved.spoken_input)
                put("receipts", JSONObject(saved.receipts).toString())
                put("meeting", saved.meeting.encode())
                if (saved.feature == Feature.SUMMARY) put("summary", saved.summary.encode())
            }
            if (recording == null && saved.audio.isNotEmpty()) {
                check(writableDatabase.update("history", values, "id=? AND audio=? AND status!=?",
                    arrayOf(saved.id, saved.audio, TakeStatus.COMPLETE.name)) == 1)
            } else writableDatabase.insertOrThrow("history", null, values)
        } catch (failure: Exception) {
            if (copied) audio(saved.audio).delete()
            throw failure
        }
        load()
    }

    suspend fun record_delivery(id: String, connector: Connector) = withContext(database) {
        val entry = entries.value.firstOrNull { it.id == id } ?: return@withContext
        val receipts = JSONObject(entry.receipts).put(connector.id, connector.name)
        writableDatabase.execSQL("UPDATE history SET receipts=? WHERE id=?", arrayOf(receipts.toString(), id))
        load()
    }

    suspend fun edit(entry: Entry, expected: Entry? = null) = withContext(database) {
        if (expected != null) check(expected.id == entry.id && entries.value.any { it == expected })
        // A delayed generation or version switch must not restore a recording deleted in the meantime.
        if (entry.feature == Feature.SUMMARY) check(entries.value.any { it.id == entry.id && it.summary.sources == entry.summary.sources })
        val values = ContentValues().apply {
            put("result", entry.text)
            put("title", entry.title)
            put("meeting", entry.meeting.encode())
            if (entry.feature == Feature.SUMMARY) put("summary", entry.summary.encode())
            if (entry.feature == Feature.SUMMARY || expected != null) {
                put("original", entry.original); put("instruction", entry.instruction); put("status", entry.status.name)
                put("model", entry.model); put("elapsed", entry.elapsed_ms)
                put("spoken_input", entry.spoken_input)
            }
        }
        check(writableDatabase.update("history", values, "id=?", arrayOf(entry.id)) == 1)
        load()
    }

    suspend fun remove(ids: Set<String>, audio_only: Boolean = false, reset_counts: Boolean = false) = withContext(database) {
        val selected = entries.value.filter { it.id in ids }
        val db = writableDatabase
        db.transaction {
            if (reset_counts) {
                require(!audio_only && selected.size == entries.value.size)
                db.execSQL("UPDATE archived_counts SET sessions=0, words=0, seconds=0, longest=0")
            } else if (!audio_only) {
                val totals = insights_for(selected, archived.value)
                db.execSQL("UPDATE archived_counts SET sessions=?, words=?, seconds=?, longest=?",
                    arrayOf<Number>(totals.sessions, totals.words, totals.seconds, totals.longest_seconds))
            }
            for (entry in selected) {
                if (audio_only && !entry.unfinished) db.update("history", ContentValues().apply { put("audio", "") }, "id=?", arrayOf(entry.id))
                else db.delete("history", "id=?", arrayOf(entry.id))
            }
            if (!audio_only && !reset_counts) {
                val remaining = entries.value.filterNot { it.id in ids }.associateBy { it.id }
                for (entry in entries.value) {
                    if (entry.id in ids || entry.summary.sources.none { it in ids }) continue
                    val sources = entry.summary.sources.distinct().mapNotNull { remaining[it] }.sortedBy { it.created }
                    val summary = entry.summary.copy(sources = sources.map { it.id })
                    val transcript = sources.joinToString("\n\n") { it.summary_source() }
                    db.update("history", ContentValues().apply {
                        put("summary", summary.encode())
                        put("original", transcript)
                        put("seconds", sources.sumOf { it.duration_seconds })
                    }, "id=?", arrayOf(entry.id))
                }
            }
        }
        load()
        auto_saves.update { active -> active.filterKeys { id -> entries.value.any { it.id == id } } }
        for (entry in selected) {
            sample_directory(entry.id).deleteRecursively()
            if (entry.audio.isNotEmpty()) {
                val file = audio(entry.audio)
                if (file.exists() && !file.delete()) throw java.io.IOException("Unable to remove recording")
            }
        }
    }
}

class Voxt : Application() {
    internal val background_take = MutableStateFlow<BackgroundTake?>(null)
    internal val history_ready = MutableStateFlow(false)
    internal val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    internal val history by lazy { History(this) }
    internal val models by lazy { ModelStore(this) }
    internal val diagnostics = Diagnostics()
    private val storage by lazy { getSharedPreferences("voxt", MODE_PRIVATE) }
    internal var setup_step: SetupStep
        get() = SetupStep.entries.firstOrNull { it.name == storage.getString("setup_step", null) } ?: SetupStep.WELCOME
        set(value) {
            storage.edit().putString("setup_step", value.name.takeUnless { value == SetupStep.WELCOME }).apply()
        }
    internal val preferences by lazy {
        val saved = read_preferences(JSONObject(storage.getString("preferences", "{}")!!))
        MutableStateFlow(saved.for_installed_models(models.initial.progress.value.installed))
    }

    override fun onCreate() {
        super.onCreate()
        scope.launch {
            val launched = System.currentTimeMillis()
            withContext(Dispatchers.IO) {
                cacheDir.listFiles()?.filter {
                    (it.name.startsWith("voxt-take-") || it.name.startsWith("voxt-library-")) && it.lastModified() < launched
                }?.forEach { it.delete() }
                File(cacheDir, "insights").listFiles()?.filter { launched - it.lastModified() > 86_400_000L }?.forEach { it.deleteRecursively() }
            }
            history.refresh()
            history_ready.value = true
        }
    }

    internal fun save(settings: Preferences) {
        if (!settings.diagnostics) diagnostics.clear()
        val available = settings.for_installed_models(models.initial.progress.value.installed)
        storage.edit().putString("preferences", available.encode().toString()).apply()
        preferences.value = available
    }
}

internal val Context.voxt: Voxt get() = applicationContext as Voxt
