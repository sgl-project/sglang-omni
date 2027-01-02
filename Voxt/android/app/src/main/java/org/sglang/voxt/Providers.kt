package org.sglang.voxt

import android.content.ActivityNotFoundException
import android.content.Intent
import android.os.SystemClock
import android.widget.Toast
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilterChip
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringArrayResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.core.net.toUri
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
internal fun Providers(app: Voxt, settings: Preferences, picker: (ServiceKind) -> Unit) {
    var editing by remember { mutableStateOf<ServiceAccount?>(null) }
    var catalog by remember { mutableStateOf(false) }
    var search by remember { mutableStateOf("") }
    Search("providers.search", search, R.string.search_accounts) { search = it }
    Group(R.string.models) {
        Line(stringResource(R.string.speech_models), Modifier.testTag("providers.speech"), value = settings.speech_label()) { picker(ServiceKind.SPEECH) }
        Divider()
        Line(stringResource(R.string.language_models), Modifier.testTag("providers.writing"),
            value = if (settings.language_choice != null) settings.language_name() else stringResource(R.string.disabled)) { picker(ServiceKind.LANGUAGE) }
    }
    Group(R.string.online) {
        for (account in settings.accounts) {
            val models = (account.speech + account.language).distinct()
            if ((models + account.name + account.endpoint).none { it.contains(search.trim(), true) }) continue
            val enabled = models - account.disabled_models
            Line(account.name, Modifier.testTag("providers.configured.${account.id}"),
                value = enabled.joinToString(", ").ifEmpty { stringResource(R.string.disabled) }) { editing = account }
            Divider()
        }
        Line("Google Gemini", Modifier.testTag("providers.google")) { editing = google_account() }
        Divider()
        Line(stringResource(R.string.custom_provider), Modifier.testTag("providers.custom")) { editing = ServiceAccount() }
        Divider()
        Line(stringResource(R.string.add_provider), Modifier.testTag("providers.add")) { catalog = true }
    }
    Caption(stringResource(R.string.service_description))
    if (catalog) {
        var query by remember { mutableStateOf("") }
        AlertDialog(onDismissRequest = { catalog = false }, modifier = Modifier.expose_test_tags(),
            title = { Text(stringResource(R.string.add_provider)) }, text = {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    Search("providers.catalog.search", query, R.string.search) { query = it }
                    for (preset in stringArrayResource(R.array.provider_presets)) {
                        val (name, address, language, speech) = preset.split('|')
                        if (!preset.contains(query.trim(), true)) continue
                        Divider()
                        Line(name, Modifier.testTag("providers.available.${name.lowercase()}")) {
                            catalog = false
                            editing = ServiceAccount(name = name, endpoint = address, language = listOf(language).filter(String::isNotBlank), speech = listOf(speech).filter(String::isNotBlank))
                        }
                    }
                }
            }, confirmButton = { TextButton({ catalog = false }, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
    }
    editing?.let { account -> ProviderDialog(app, account, settings.accounts.any { it.id == account.id }) { editing = null } }
}

@Composable
internal fun ProviderDialog(app: Voxt, account: ServiceAccount, existing: Boolean = false, dismiss: () -> Unit) {
    EditProvider(app, account, existing, dismiss) { updated ->
        val current = app.preferences.value
        val next = when {
            updated == null -> current.with_accounts(current.accounts.filterNot { it.id == account.id })
            existing -> current.with_accounts(current.accounts.map { if (it.id == updated.id) updated else it })
            else -> current.connect(updated)
        }
        app.save(next)
        dismiss()
    }
}

@Composable
internal fun SecretInput(value: String, saved: Boolean, enabled: Boolean, required: Boolean = false, change: (String) -> Unit) {
    OutlinedTextField(value, { change(it.trim()) }, Modifier.fillMaxWidth().testTag("provider.apiKey"),
        label = { Text(stringResource(if (required) R.string.google_key else R.string.api_key)) }, singleLine = true, enabled = enabled,
        visualTransformation = PasswordVisualTransformation(), keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password))
    if (saved) Caption(stringResource(R.string.key_saved))
}

@Composable
private fun EditProvider(app: Voxt, account: ServiceAccount, existing: Boolean, dismiss: () -> Unit, update: (ServiceAccount?) -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var label by remember { mutableStateOf(account.name) }
    var endpoint by remember { mutableStateOf(account.endpoint) }
    var language by remember { mutableStateOf(account.language.joinToString(", ")) }
    var speech by remember { mutableStateOf(account.speech.joinToString(", ")) }
    var disabled by remember { mutableStateOf(account.disabled_models) }
    var managing by remember { mutableStateOf(false) }
    var token by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var status by remember(label, endpoint, language, speech, token, disabled) { mutableStateOf("") }
    var remove by remember { mutableStateOf(false) }
    val protected = account.encrypted_key.isNotEmpty()
    val google = account.endpoint.trimEnd('/') == GOOGLE_API
    val quick = google && !existing
    var advanced by remember { mutableStateOf(!quick) }
    fun models(text: String): List<String> = text.split(',', '，', '\n').map(String::trim).filter(String::isNotBlank).distinct()
    val language_models = models(language)
    val speech_models = models(speech)
    val catalog = (language_models + speech_models).distinct()
    val candidate = account.copy(name = label.trim(), endpoint = endpoint, speech = speech_models, language = language_models,
        disabled_models = disabled.intersect(catalog.toSet()))
    fun perform(test: ServiceKind? = null) {
        if (endpoint.trimEnd('/') == GOOGLE_API && !protected && token.isBlank()) {
            status = context.getString(R.string.google_key_required)
            return
        }
        if (!valid_endpoint(endpoint) || candidate.name.isBlank() || candidate.language.isEmpty() && candidate.speech.isEmpty() ||
            protected && endpoint != account.endpoint && token.isEmpty() || !account.exact_path &&
            (endpoint.trimEnd('/').endsWith("/chat/completions") || endpoint.trimEnd('/').endsWith("/audio/transcriptions"))) {
            status = context.getString(R.string.invalid_service)
            return
        }
        busy = true
        status = ""
        scope.launch {
            try {
                val encrypted = if (token.isBlank()) account.encrypted_key else withContext(Dispatchers.IO) { protect_key(token, endpoint) }
                val ready = candidate.copy(encrypted_key = encrypted)
                if (test == null) {
                    update(ready)
                    Toast.makeText(context, R.string.service_saved, Toast.LENGTH_SHORT).show()
                } else {
                    val started = SystemClock.elapsedRealtime()
                    val model = ready.models(test).first()
                    val answer = if (test == ServiceKind.LANGUAGE) {
                        Services.write(ready.service(test, model), Prompt("Reply only with OK.", "Hello"))
                    } else {
                        val settings = Preferences(accounts = listOf(ready), speech_choice = OnlineModel(ready.id, model))
                        transcribe_audio(demo_audio(app), settings) {}
                    }
                    check(answer.isNotBlank())
                    status = context.getString(R.string.service_connected, model, SystemClock.elapsedRealtime() - started, answer.take(100))
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                status = context.getString(failure.service_notice())
            } finally {
                busy = false
            }
        }
    }
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), title = { Text(if (google) "Google Gemini" else stringResource(R.string.providers)) }, text = {
        Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (!existing) Caption(stringResource(R.string.connect_hint))
            if (google) {
                Caption("generativelanguage.googleapis.com")
                SecretInput(token, protected, !busy, required = true) { token = it }
                TextButton({
                    val page = "https://aistudio.google.com/apikey"
                    try {
                        context.startActivity(Intent(Intent.ACTION_VIEW, page.toUri()))
                    } catch (missing: ActivityNotFoundException) {
                        status = page
                    }
                }, Modifier.testTag("provider.getKey")) {
                    Text(stringResource(R.string.get_google_key))
                }
            }
            if (quick) Line(stringResource(R.string.manage_account_models), Modifier.testTag("provider.advanced"),
                value = if (advanced) "" else GOOGLE_MODEL) { advanced = !advanced }
            if (advanced) {
                OutlinedTextField(label, { label = it.take(80) }, Modifier.testTag("provider.name").fillMaxWidth(), enabled = !busy,
                    label = { Text(stringResource(R.string.account_name)) }, singleLine = true)
                if (catalog.isNotEmpty()) {
                    Line(stringResource(R.string.manage_account_models), Modifier.testTag("provider.models"),
                        value = "${catalog.size - candidate.disabled_models.size} / ${catalog.size}", action = if (busy) null else ({ managing = true }))
                }
                if (!google) OutlinedTextField(endpoint, { endpoint = it.trim() }, Modifier.testTag("provider.endpoint").fillMaxWidth(), enabled = !busy,
                    label = { Text(stringResource(if (account.exact_path) R.string.endpoint else R.string.base_url)) }, singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri))
                if (!google) SecretInput(token, protected, !busy) { token = it }
                Caption(stringResource(R.string.manage_models))
                if (!account.exact_path || account.language.isNotEmpty()) {
                    OutlinedTextField(language, { language = it.take(1500) }, Modifier.testTag("provider.language").fillMaxWidth(),
                        label = { Text(stringResource(R.string.language_models)) }, enabled = !busy, maxLines = 4)
                }
                if (!account.exact_path || account.speech.isNotEmpty()) {
                    OutlinedTextField(speech, { speech = it.take(1500) }, Modifier.testTag("provider.speech").fillMaxWidth(),
                        label = { Text(stringResource(R.string.speech_models)) }, enabled = !busy, maxLines = 4)
                }
            }
            if (candidate.disabled_models.size < catalog.size) Caption(stringResource(R.string.test_service_hint))
            for (kind in ServiceKind.entries) {
                val model = candidate.models(kind).firstOrNull() ?: continue
                TextButton({ perform(kind) }, Modifier.testTag("provider.test.${kind.name.lowercase()}"), enabled = !busy) {
                    Text(stringResource(if (kind == ServiceKind.SPEECH) R.string.test_speech else R.string.test_writing, model))
                }
            }
            if (busy || status.isNotBlank()) Caption(if (busy) stringResource(R.string.processing) else status, Modifier.testTag("provider.status"))
            if (existing) TextButton({ remove = true }, Modifier.testTag("provider.forget"), enabled = !busy) { Text(stringResource(R.string.forget)) }
        }
    }, confirmButton = {
        TextButton({ perform() }, Modifier.testTag("provider.save"), enabled = !busy) { Text(stringResource(if (existing) R.string.save else R.string.save_use)) }
    }, dismissButton = { TextButton(dismiss, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
    if (managing) {
        var query by remember { mutableStateOf("") }
        var enabled_only by remember { mutableStateOf(false) }
        val visible = catalog.filter { it.contains(query.trim(), true) && (!enabled_only || it !in disabled) }
        AlertDialog(onDismissRequest = { managing = false }, modifier = Modifier.expose_test_tags(),
            title = { Text(stringResource(R.string.manage_account_models)) }, text = {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    Search("provider.models.search", query, R.string.search) { query = it }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilterChip(!enabled_only, { enabled_only = false }, { Text(stringResource(R.string.all)) }, Modifier.testTag("provider.models.all"))
                        FilterChip(enabled_only, { enabled_only = true }, { Text("${stringResource(R.string.enabled_keyboard)} (${catalog.size - candidate.disabled_models.size})") },
                            Modifier.testTag("provider.models.enabled"))
                    }
                    if (visible.isEmpty()) Caption(stringResource(R.string.no_results))
                    for (model in visible) {
                        val hint = when {
                            model !in language_models -> R.string.speech_models
                            model !in speech_models -> R.string.language_models
                            else -> null
                        }
                        Toggle("provider.model.$model", model, model !in disabled, hint) { enabled ->
                            disabled = if (enabled) disabled - model else disabled + model
                        }
                    }
                }
            }, confirmButton = { TextButton({ managing = false }, Modifier.testTag("provider.models.done")) { Text(stringResource(R.string.done)) } })
    }
    if (remove) Confirm(stringResource(R.string.service_removed), R.string.remove, { remove = false }) { update(null) }
}
