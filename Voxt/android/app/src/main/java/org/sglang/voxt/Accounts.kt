package org.sglang.voxt

import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

private const val RECENT_MODELS = 5

internal data class OnlineModel(val account: String, val model: String) {
    fun encode(): JSONArray = JSONArray(listOf(account, model))
}

internal data class ServiceAccount(
    val id: String = UUID.randomUUID().toString(),
    val name: String = "",
    val endpoint: String = "",
    val speech: List<String> = emptyList(),
    val language: List<String> = emptyList(),
    val encrypted_key: String = "",
    val exact_path: Boolean = false,
    val disabled_models: Set<String> = emptySet(),
) {
    fun encode(): JSONObject = JSONObject().put("id", id).put("name", name).put("endpoint", endpoint)
        .put("speech", JSONArray(speech)).put("language", JSONArray(language))
        .put("encrypted_key", encrypted_key).put("exact_path", exact_path)
        .put("disabled_models", JSONArray(disabled_models))

    fun catalog(kind: Download): List<String> = if (kind == Download.SPEECH) speech else language

    fun models(kind: Download): List<String> = catalog(kind) - disabled_models

    fun service(kind: Download, model: String): Provider {
        require(model in models(kind) && valid_endpoint(endpoint))
        val path = if (kind == Download.SPEECH) "/audio/transcriptions" else "/chat/completions"
        val url = if (exact_path) endpoint else endpoint.trimEnd('/') + path
        return Provider(url, model, encrypted_key, endpoint)
    }
}

internal data class Provider(val endpoint: String, val model: String, val encrypted_key: String, val key_address: String)

internal fun Preferences.service(kind: Download): Provider {
    val choice = requireNotNull(if (kind == Download.SPEECH) speech_choice else language_choice)
    return accounts.single { it.id == choice.account }.service(kind, choice.model)
}

internal fun Preferences.select_service(kind: Download, choice: OnlineModel, enable: Boolean = false): Preferences {
    val account = accounts.single { it.id == choice.account }
    require(choice.model in account.catalog(kind) && (enable || choice.model !in account.disabled_models))
    val updated = if (choice.model in account.disabled_models) {
        copy(accounts = accounts.map { if (it.id == account.id) it.copy(disabled_models = it.disabled_models - choice.model) else it })
    } else this
    val previous = if (kind == Download.SPEECH) recent_speech else recent_language
    val recent = (listOf(choice) + previous).distinct().take(RECENT_MODELS)
    return when (kind) {
        Download.SPEECH -> updated.copy(speech_model = SpeechModel.SERVICE, speech_choice = choice, recent_speech = recent)
        Download.LANGUAGE -> updated.copy(language_model = LanguageModel.SERVICE, language_choice = choice, recent_language = recent, cleanup = true)
    }
}

internal fun Preferences.with_accounts(updated: List<ServiceAccount>): Preferences {
    fun keep(choice: OnlineModel?, kind: Download): OnlineModel? {
        val previous = accounts.find { it.id == choice?.account } ?: return null
        val next = updated.find { it.id == previous.id } ?: return null
        return choice?.takeIf { previous.endpoint == next.endpoint && previous.exact_path == next.exact_path && it.model in next.models(kind) }
    }
    val speech = keep(speech_choice, Download.SPEECH)
    val language = keep(language_choice, Download.LANGUAGE)
    val recording = keep(recording_choice, Download.SPEECH)
    val summary = keep(summary_choice, Download.LANGUAGE)
    return copy(accounts = updated, speech_choice = speech, language_choice = language,
        recording_choice = recording, summary_choice = summary,
        recent_speech = recent_speech.mapNotNull { keep(it, Download.SPEECH) },
        recent_language = recent_language.mapNotNull { keep(it, Download.LANGUAGE) },
        speech_model = if (speech_model == SpeechModel.SERVICE && speech == null) SpeechModel.SMALL else speech_model,
        language_model = if (language_model == LanguageModel.SERVICE && language == null) LanguageModel.SMALL else language_model,
        recording_model = if (recording_model == SpeechModel.SERVICE && recording == null) SpeechModel.SMALL else recording_model,
        summary_model = if (summary_model == LanguageModel.SERVICE && summary == null) LanguageModel.SMALL else summary_model)
}

internal fun Preferences.read_accounts(json: JSONObject): Preferences {
    val saved = json.optJSONArray("accounts")
    if (saved == null) {
        fun legacy(name: String, kind: Download): ServiceAccount? {
            val value = json.optJSONObject(name) ?: return null
            val model = value.optString("model").takeIf { it.isNotBlank() } ?: return null
            val endpoint = value.optString("endpoint").takeIf(::valid_endpoint) ?: return null
            return ServiceAccount(name, model, endpoint, speech = if (kind == Download.SPEECH) listOf(model) else emptyList(),
                language = if (kind == Download.LANGUAGE) listOf(model) else emptyList(),
                encrypted_key = value.optString("encrypted_key"), exact_path = true)
        }
        val speech = legacy("speech_service", Download.SPEECH)
        val language = legacy("language_service", Download.LANGUAGE)
        val speech_model_id = speech?.let { OnlineModel(it.id, it.speech.single()) }
        val language_model_id = language?.let { OnlineModel(it.id, it.language.single()) }
        val migrated = copy(accounts = listOfNotNull(speech, language), speech_choice = speech_model_id, language_choice = language_model_id,
            recording_choice = speech_model_id.takeIf { recording_model == SpeechModel.SERVICE },
            summary_choice = language_model_id.takeIf { summary_model == LanguageModel.SERVICE })
        return migrated.with_accounts(migrated.accounts)
    }
    fun choice(name: String): OnlineModel? = json.optJSONArray(name)?.let { OnlineModel(it.getString(0), it.getString(1)) }
    fun recent(name: String): List<OnlineModel> {
        val rows = json.optJSONArray(name) ?: return emptyList()
        return List(minOf(rows.length(), RECENT_MODELS)) { index ->
            val row = rows.getJSONArray(index)
            OnlineModel(row.getString(0), row.getString(1))
        }.distinct()
    }
    val accounts = List(saved.length()) { index ->
        val value = saved.getJSONObject(index)
        fun models(name: String): List<String> = value.optJSONArray(name)?.let { List(it.length(), it::getString) }.orEmpty()
        ServiceAccount(value.getString("id"), value.getString("name"), value.getString("endpoint"), models("speech"),
            models("language"), value.optString("encrypted_key"), value.optBoolean("exact_path"), models("disabled_models").toSet())
    }
    val restored = copy(accounts = accounts, speech_choice = choice("speech_choice"), language_choice = choice("language_choice"),
        recent_speech = recent("recent_speech"), recent_language = recent("recent_language"),
        recording_choice = choice("recording_choice"), summary_choice = choice("summary_choice"))
    return restored.with_accounts(accounts)
}
