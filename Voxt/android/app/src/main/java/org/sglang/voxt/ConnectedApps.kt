package org.sglang.voxt

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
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
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull

@Composable
internal fun ConnectedApps(app: Voxt, settings: Preferences) {
    var query by remember { mutableStateOf("") }
    var editing by remember { mutableStateOf<Connector?>(null) }
    var automatic by remember { mutableStateOf<Connector?>(null) }
    fun set_automatic(connector: Connector, content: ContentScope?) {
        val current = app.preferences.value
        app.save(current.copy(connectors = current.connectors.map { if (it == connector) it.copy(auto_save = content) else it }))
        automatic = null
    }
    val search = query.trim()
    Search("connectors.search", query, R.string.search_connectors) { query = it }
    Group {
        if (settings.connectors.isEmpty()) Caption(stringResource(R.string.no_connectors))
        for (connector in settings.connectors) {
            if (!connector.name.contains(search, true) && !connector.endpoint.contains(search, true)) continue
            Line(connector.name, Modifier.testTag("connectors.connected.${connector.id}"), value = connector.action?.name.orEmpty()) { editing = connector }
            Toggle("connector.detail.autoSend.${connector.id}", R.string.auto_save_summary, connector.auto_save != null) { enabled ->
                if (enabled) automatic = connector else set_automatic(connector, null)
            }
            connector.auto_save?.let { content ->
                Line(stringResource(R.string.save_content), Modifier.testTag("connector.scope.${connector.id}"), value = stringResource(content.label)) {
                    automatic = connector
                }
            }
            Divider()
        }
        val url = search.takeIf(::valid_endpoint).orEmpty()
        Line(stringResource(R.string.add_connector), Modifier.testTag("connectors.addCustom")) { editing = Connector(endpoint = url) }
    }
    Caption(stringResource(R.string.connector_hint))
    Group(R.string.connector_directory) {
        for (preset in stringArrayResource(R.array.connector_presets)) {
            val (id, name, address) = preset.split('|')
            val display = if (id == "feishu") stringResource(R.string.feishu) else name
            if (!preset.contains(search, true) && !display.contains(search, true)) continue
            Line(display, Modifier.testTag("connectors.row.$id"), value = address.toHttpUrlOrNull()?.host.orEmpty()) {
                editing = Connector(name = display, endpoint = address)
            }
            Divider()
        }
    }
    automatic?.let { connector ->
        var content by remember(connector) { mutableStateOf(connector.auto_save ?: ContentScope.SUMMARY) }
        AlertDialog(onDismissRequest = { automatic = null }, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(R.string.auto_save_summary)) },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    Text(connector.details())
                    Caption(stringResource(R.string.auto_save_hint))
                    for (choice in ContentScope.entries) Line(stringResource(choice.label), Modifier.testTag("connector.autoSend.${choice.name.lowercase()}"),
                        selected = choice == content) { content = choice }
                }
            }, confirmButton = {
                TextButton({ set_automatic(connector, content) }, Modifier.testTag("dialog.confirm")) { Text(stringResource(R.string.confirm)) }
            }, dismissButton = { TextButton({ automatic = null }, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
    }
    editing?.let { connector ->
        EditConnector(connector, { editing = null }) { connected ->
            val current = app.preferences.value
            val remaining = current.connectors.filterNot { it.id == connector.id }
            val updated = if (connected == connector) connected else connected?.copy(auto_save = null)
            app.save(current.copy(connectors = remaining + listOfNotNull(updated)))
            editing = null
        }
    }
}

private fun Connector.details(): String = (listOf(name, endpoint, action?.name.orEmpty()) +
    destination.map { "${it.key} · ${it.value}" }).joinToString("\n")

@Composable
private fun EditConnector(initial: Connector, dismiss: () -> Unit, update: (Connector?) -> Unit) {
    val scope = rememberCoroutineScope()
    var name by remember { mutableStateOf(initial.name) }
    var endpoint by remember { mutableStateOf(initial.endpoint) }
    var token by remember { mutableStateOf("") }
    var header by remember { mutableStateOf(initial.header) }
    var busy by remember { mutableStateOf(false) }
    var remove by remember { mutableStateOf(false) }
    var error by remember(endpoint, token, header) { mutableStateOf<Int?>(null) }
    var actions by remember(endpoint, token, header) { mutableStateOf(if (endpoint == initial.endpoint && token.isBlank() && header == initial.header) listOfNotNull(initial.action) else emptyList()) }
    var action by remember(actions) { mutableStateOf(actions.firstOrNull()) }
    var destination by remember(action, endpoint) { mutableStateOf(if (action == initial.action && endpoint == initial.endpoint) initial.destination else emptyMap()) }
    var encrypted by remember(endpoint, token, header) { mutableStateOf(initial.encrypted_key) }
    val saved = initial.encrypted_key.isNotEmpty()
    val can_connect = valid_endpoint(endpoint) && (!saved || token.isNotBlank() || endpoint == initial.endpoint && header == initial.header) &&
        (header.isBlank() || token.isNotBlank() || saved)
    fun connect() {
        busy = true
        error = null
        scope.launch {
            try {
                val protected = if (token.isBlank()) initial.encrypted_key else withContext(Dispatchers.IO) { protect_key(token, endpoint) }
                val service = initial.copy(endpoint = endpoint, encrypted_key = protected, header = header)
                actions = Notebook(service).discover()
                encrypted = protected
                if (actions.isEmpty()) error = R.string.no_note_actions
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                error = R.string.connector_error
            } finally {
                busy = false
            }
        }
    }
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(R.string.connected_apps)) }, text = {
        Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(name, { name = it.take(80) }, Modifier.testTag("connector.name").fillMaxWidth(),
                label = { Text(stringResource(R.string.connector_name)) }, singleLine = true, enabled = !busy)
            OutlinedTextField(endpoint, { endpoint = it.trim() }, Modifier.testTag("connector.endpoint").fillMaxWidth(),
                label = { Text(stringResource(R.string.endpoint)) }, enabled = !busy, singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri))
            SecretInput(token, saved, !busy) { token = it }
            OutlinedTextField(header, { header = it.trim() }, Modifier.testTag("connector.header").fillMaxWidth(), enabled = !busy,
                label = { Text(stringResource(R.string.custom_header)) }, singleLine = true)
            Caption(stringResource(R.string.connector_auth))
            if (actions.isNotEmpty()) {
                Caption(stringResource(R.string.choose_action))
                for (available in actions) {
                    Line(available.name, Modifier.testTag("connector.action.${available.name}"), selected = action == available) { action = available }
                }
                for (field in action?.parameters.orEmpty()) {
                    OutlinedTextField(destination[field].orEmpty(), { destination = destination + (field to it.take(500)) },
                        Modifier.testTag("connector.field.$field").fillMaxWidth(), label = { Text(field) }, enabled = !busy, singleLine = true)
                }
                TextButton(::connect, Modifier.testTag("connector.refresh"), enabled = can_connect && !busy) { Text(stringResource(R.string.refresh_actions)) }
            }
            if (initial.action != null) TextButton({ remove = true }, Modifier.testTag("connector.disconnect"), enabled = !busy) { Text(stringResource(R.string.disconnect)) }
        }
    }, confirmButton = {
        val selected = action
        if (selected == null) TextButton(::connect, Modifier.testTag("connector.connect"), enabled = can_connect && !busy) {
            Text(stringResource(if (busy) R.string.processing else R.string.connect))
        } else TextButton({
            val address = requireNotNull(endpoint.toHttpUrlOrNull())
            update(initial.copy(name = name.trim().ifBlank { address.host }, endpoint = endpoint, action = selected, encrypted_key = encrypted,
                header = header, destination = destination.filterKeys { it in selected.parameters }))
        }, Modifier.testTag("connector.save"), enabled = can_connect && !busy && selected.parameters.all { !destination[it].isNullOrBlank() }) {
            Text(stringResource(R.string.save))
        }
    }, dismissButton = { TextButton(dismiss, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
    error?.let { message ->
        AlertDialog(onDismissRequest = { error = null }, modifier = Modifier.expose_test_tags(), text = { Text(stringResource(message)) },
            confirmButton = { TextButton({ error = null }, Modifier.testTag("dialog.close")) { Text(stringResource(R.string.done)) } })
    }
    if (remove) Confirm(stringResource(R.string.disconnect_confirm), R.string.disconnect, { remove = false }) { update(null) }
}

@Composable
internal fun SentReceipts(entry: Entry) {
    for ((id, name) in entry.receipts) Caption(stringResource(R.string.saved_to, name), Modifier.testTag("meeting.receipt.$id"))
}

@Composable
internal fun SendNote(workspace: Workspace, settings: Preferences, entry: Entry, initial: ContentScope, close: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var selection by remember { mutableStateOf(initial) }
    var confirming by remember { mutableStateOf<Connector?>(null) }
    var busy by remember { mutableStateOf(false) }
    var failed by remember(selection) { mutableStateOf(false) }
    var sent by remember(entry.id) { mutableStateOf(entry.receipts.keys) }
    var expanded by remember(selection) { mutableStateOf(false) }
    val text = selection.content(entry)
    val subject = context.note_subject(entry)
    AlertDialog(onDismissRequest = { if (!busy) close() }, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(R.string.send_to)) }, text = {
        Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (entry.feature == Feature.SUMMARY && entry.original.isNotBlank()) {
                for (choice in ContentScope.entries) Line(stringResource(choice.label), Modifier.testTag("send.scope.${choice.name.lowercase()}"),
                    selected = selection == choice) { if (!busy) selection = choice }
                Divider()
            }
            Caption(stringResource(R.string.send_hint))
            Text(if (expanded || text.length <= 240) text else text.take(240) + "…", Modifier.testTag("send.preview"))
            if (text.length > 240) TextButton({ expanded = !expanded }, Modifier.testTag("send.expand")) {
                Text(stringResource(if (expanded) R.string.collapse_preview else R.string.expand_preview))
            }
            Divider()
            if (settings.connectors.isEmpty()) Caption(stringResource(R.string.no_connectors))
            for (connector in settings.connectors) {
                if (connector.id in sent) Caption(stringResource(R.string.saved_to, connector.name), Modifier.testTag("send.saved.${connector.id}"))
                Line(connector.name, Modifier.testTag("send.action.${connector.id}"),
                    value = stringResource(if (connector.id in sent) R.string.saved_again else R.string.send)) {
                    if (!busy) confirming = connector
                }
            }
            if (busy || failed) Caption(stringResource(if (busy) R.string.processing else R.string.send_error), Modifier.testTag("send.status"))
        }
    }, confirmButton = { TextButton(close, Modifier.testTag("dialog.close"), enabled = !busy) { Text(stringResource(R.string.done)) } },
        dismissButton = {
            TextButton({
                close()
                workspace.section = Section.CONNECTORS
                workspace.tab = Tab.SETTINGS
            }, Modifier.testTag("send.manageConnectors"), enabled = !busy) { Text(stringResource(R.string.connected_apps)) }
        })
    confirming?.let { connector ->
        Confirm(stringResource(R.string.send_confirm, connector.details(), text.length), R.string.send, { confirming = null }) {
            busy = true
            failed = false
            scope.launch {
                try {
                    Notebook(connector).save(subject, text)
                    sent = sent + connector.id
                    workspace.draft.result?.takeIf { it.id == entry.id }?.let { draft ->
                        workspace.replace_draft(draft.copy(receipts = draft.receipts + (connector.id to connector.name)))
                    }
                    context.file_action { workspace.app.history.record_delivery(entry.id, connector) }
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (failure: Exception) {
                    failed = true
                } finally {
                    busy = false
                }
            }
        }
    }
}
