package org.sglang.voxt

import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

private const val RECENT_MODELS = 5
internal const val GOOGLE_API = "https://generativelanguage.googleapis.com/v1beta/openai"
internal const val GOOGLE_MODEL = "gemini-3.1-flash-lite"
internal enum class ServiceKind { SPEECH, LANGUAGE }

internal fun google_account() = ServiceAccount(name = "Google Gemini", endpoint = GOOGLE_API,
    speech = listOf(GOOGLE_MODEL), language = listOf(GOOGLE_MODEL))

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

    fun catalog(kind: ServiceKind): List<String> = if (kind == ServiceKind.SPEECH) speech else language

    fun models(kind: ServiceKind): List<String> = catalog(kind) - disabled_models

    fun service(kind: ServiceKind, model: String): Provider {
        require(model in models(kind) && valid_endpoint(endpoint))
        val audio_chat = kind == ServiceKind.SPEECH && !exact_path && endpoint.trimEnd('/') == GOOGLE_API
        val path = if (kind == ServiceKind.SPEECH && !audio_chat) "/audio/transcriptions" else "/chat/completions"
        val url = if (exact_path) endpoint else endpoint.trimEnd('/') + path
        return Provider(url, model, encrypted_key, endpoint, audio_chat)
    }
}

internal data class Provider(val endpoint: String, val model: String, val encrypted_key: String, val key_address: String, val audio_chat: Boolean = false)

internal fun Preferences.service(kind: ServiceKind): Provider {
    val choice = requireNotNull(if (kind == ServiceKind.SPEECH) speech_choice else language_choice)
    return accounts.single { it.id == choice.account }.service(kind, choice.model)
}

internal fun Preferences.select_service(kind: ServiceKind, choice: OnlineModel, enable: Boolean = false): Preferences {
    val account = accounts.single { it.id == choice.account }
    require(choice.model in account.catalog(kind) && (enable || choice.model !in account.disabled_models))
    val updated = if (choice.model in account.disabled_models) {
        copy(accounts = accounts.map { if (it.id == account.id) it.copy(disabled_models = it.disabled_models - choice.model) else it })
    } else this
    val previous = if (kind == ServiceKind.SPEECH) recent_speech else recent_language
    val recent = (listOf(choice) + previous).distinct().take(RECENT_MODELS)
    return when (kind) {
        ServiceKind.SPEECH -> updated.copy(speech_choice = choice, recent_speech = recent)
        ServiceKind.LANGUAGE -> updated.copy(language_choice = choice, recent_language = recent, cleanup = true,
            auto_summary = auto_summary && (!inherit_summary || language_choice == choice))
    }
}

internal fun Preferences.with_accounts(updated: List<ServiceAccount>): Preferences {
    fun keep(choice: OnlineModel?, kind: ServiceKind): OnlineModel? {
        val previous = accounts.find { it.id == choice?.account } ?: return null
        val next = updated.find { it.id == previous.id } ?: return null
        return choice?.takeIf { previous.endpoint == next.endpoint && previous.exact_path == next.exact_path && it.model in next.models(kind) }
    }
    val speech = keep(speech_choice, ServiceKind.SPEECH)
    val language = keep(language_choice, ServiceKind.LANGUAGE)
    val recording = keep(recording_choice, ServiceKind.SPEECH)
    val summary = keep(summary_choice, ServiceKind.LANGUAGE)
    return copy(accounts = updated, speech_choice = speech, language_choice = language,
        recording_choice = recording, summary_choice = summary,
        recent_speech = recent_speech.mapNotNull { keep(it, ServiceKind.SPEECH) },
        recent_language = recent_language.mapNotNull { keep(it, ServiceKind.LANGUAGE) },
        auto_summary = auto_summary && (if (inherit_summary) language else summary) != null)
}

// Save and use only fills unconfigured roles. Editing an existing account never enables a replacement.
internal fun Preferences.connect(account: ServiceAccount): Preferences {
    var updated = with_accounts(accounts + account)
    if (speech_choice == null && account.models(ServiceKind.SPEECH).isNotEmpty()) {
        updated = updated.select_service(ServiceKind.SPEECH, OnlineModel(account.id, account.models(ServiceKind.SPEECH).first()))
    }
    if (language_choice == null && account.models(ServiceKind.LANGUAGE).isNotEmpty()) {
        updated = updated.select_service(ServiceKind.LANGUAGE, OnlineModel(account.id, account.models(ServiceKind.LANGUAGE).first()))
    }
    return updated.copy(
        inherit_recording = inherit_recording || recording_choice == null && speech_choice == null && updated.speech_choice != null,
        inherit_summary = inherit_summary || summary_choice == null && language_choice == null && updated.language_choice != null,
    )
}

internal fun Preferences.read_accounts(json: JSONObject): Preferences {
    val saved = json.optJSONArray("accounts")
    if (saved == null) {
        fun legacy(name: String, kind: ServiceKind): ServiceAccount? {
            val value = json.optJSONObject(name) ?: return null
            val model = value.optString("model").takeIf { it.isNotBlank() } ?: return null
            val endpoint = value.optString("endpoint").takeIf(::valid_endpoint) ?: return null
            return ServiceAccount(name, model, endpoint, speech = if (kind == ServiceKind.SPEECH) listOf(model) else emptyList(),
                language = if (kind == ServiceKind.LANGUAGE) listOf(model) else emptyList(),
                encrypted_key = value.optString("encrypted_key"), exact_path = true)
        }
        val speech = legacy("speech_service", ServiceKind.SPEECH)
        val language = legacy("language_service", ServiceKind.LANGUAGE)
        val speech_model_id = speech?.let { OnlineModel(it.id, it.speech.single()) }
        val language_model_id = language?.let { OnlineModel(it.id, it.language.single()) }
        val migrated = copy(accounts = listOfNotNull(speech, language), speech_choice = speech_model_id.takeIf { json.optString("speech_model") == "SERVICE" },
            language_choice = language_model_id.takeIf { json.optString("language_model") == "SERVICE" },
            recording_choice = speech_model_id.takeIf { json.optString("recording_model") == "SERVICE" },
            summary_choice = language_model_id.takeIf { json.optString("summary_model") == "SERVICE" })
        return migrated.with_accounts(migrated.accounts)
    }
    // Old builds kept the last online selection even after switching back to a different engine.
    fun choice(name: String): OnlineModel? {
        val engine = json.optString("${name}_model")
        if (engine.isNotBlank() && engine != "SERVICE") return null
        return json.optJSONArray("${name}_choice")?.let { OnlineModel(it.getString(0), it.getString(1)) }
    }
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
    val restored = copy(accounts = accounts, speech_choice = choice("speech"), language_choice = choice("language"),
        recent_speech = recent("recent_speech"), recent_language = recent("recent_language"),
        recording_choice = choice("recording"), summary_choice = choice("summary"))
    return restored.with_accounts(accounts)
}
