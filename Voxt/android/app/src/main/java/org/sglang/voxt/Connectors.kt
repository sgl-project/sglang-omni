package org.sglang.voxt

import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okio.BufferedSource
import org.json.JSONObject
import java.io.IOException
import java.text.DateFormat
import java.util.Date
import java.util.UUID
import kotlin.coroutines.resume

private const val PROTOCOL_VERSION = "2025-03-26"
private const val MAX_TOOL_PAGES = 10
private val content_names = listOf("content", "text", "body", "markdown", "description", "message", "note")
private val title_names = listOf("title", "name", "subject", "summary")
private val writing_action = Regex("(?:^|[_.-])(?:create|save|add|append|write|post|insert)(?:$|[_.-]|[A-Z])")
private val reserved_headers = setOf("host", "connection", "content-length", "content-type", "transfer-encoding", "accept",
    "mcp-session-id", "mcp-protocol-version", "cookie", "proxy-authorization", "upgrade")

internal data class NoteAction(val name: String, val content: String, val title: String = "", val parameters: List<String> = emptyList()) {
    fun arguments(subject: String, text: String, destination: Map<String, String>): JSONObject {
        require(content.isNotBlank() && text.isNotBlank())
        val arguments = JSONObject().put(content, text)
        if (title.isNotBlank()) arguments.put(title, subject)
        for (parameter in parameters) arguments.put(parameter, destination.getValue(parameter).also { require(it.isNotBlank()) })
        return arguments
    }
}

internal fun note_action(tool: JSONObject): NoteAction? {
    val name = tool.optString("name").takeIf { it.isNotBlank() } ?: return null
    if (!writing_action.containsMatchIn(name)) return null
    val annotations = tool.optJSONObject("annotations")
    if (annotations?.optBoolean("readOnlyHint") == true || annotations?.optBoolean("destructiveHint") == true) return null
    val schema = tool.optJSONObject("inputSchema") ?: return null
    val properties = schema.optJSONObject("properties") ?: return null
    val strings = properties.keys().asSequence().filter { properties.optJSONObject(it)?.optString("type") == "string" }.toList()
    val content = content_names.firstOrNull { it in strings } ?: return null
    val title = title_names.firstOrNull { it in strings }.orEmpty()
    val required = schema.optJSONArray("required")?.let { List(it.length(), it::getString) }.orEmpty()
    if (!strings.containsAll(required)) return null
    return NoteAction(name, content, title, required.filterNot { it == title || it == content })
}

internal data class Connector(
    val id: String = UUID.randomUUID().toString(),
    val name: String = "",
    val endpoint: String = "",
    val encrypted_key: String = "",
    val header: String = "",
    val action: NoteAction? = null,
    val destination: Map<String, String> = emptyMap(),
    val auto_save: ContentScope? = null,
) {
    fun encode(): JSONObject = JSONObject().put("id", id).put("name", name).put("endpoint", endpoint)
        .put("encrypted_key", encrypted_key).put("header", header).put("action", requireNotNull(action).name)
        .put("content", action.content).put("title", action.title).put("destination", JSONObject(destination))
        .put("auto_save", auto_save?.name)

    companion object {
        fun read(value: JSONObject): Connector {
            val fields = value.getJSONObject("destination")
            val destination = fields.keys().asSequence().associateWith { fields.getString(it) }
            val action = NoteAction(value.getString("action"), value.getString("content"), value.optString("title"), destination.keys.toList())
            return Connector(value.getString("id"), value.getString("name"), value.getString("endpoint"),
                value.optString("encrypted_key"), value.optString("header"), action, destination,
                ContentScope.entries.firstOrNull { it.name == value.optString("auto_save") })
        }
    }
}

internal fun Context.note_subject(entry: Entry): String = entry.title.ifBlank {
    val format = DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT, resources.configuration.locales[0])
    getString(entry.feature.title) + " · " + format.format(Date(entry.created))
}

internal data class AutoSave(val sending: Boolean = false, val failed: Set<String> = emptySet())

internal suspend fun History.auto_save_summary(entry: Entry, approved: List<Connector>, settings: StateFlow<Preferences>, subject: String) {
    if (entry.feature != Feature.SUMMARY || entry.unfinished || entry.summary.other_versions.isNotEmpty()) return
    val targets = approved.filter { it.auto_save != null && it.id !in entry.receipts }
    if (targets.isEmpty() || entry !in entries.value) return
    val failures = mutableSetOf<String>()
    do {
        val active = auto_saves.value
        if (entry.id in active) return
    } while (!auto_saves.compareAndSet(active, active + (entry.id to AutoSave(sending = true))))
    try {
        for (connector in targets) {
            // A destination or its consent may have changed while the model or another service was running.
            val current = settings.value
            if (!current.save_history || connector !in current.connectors) continue
            val saved = entries.value.firstOrNull { it.id == entry.id } ?: break
            if (saved.copy(receipts = entry.receipts) != entry || connector.id in saved.receipts) continue
            try {
                val content = requireNotNull(connector.auto_save).content(saved)
                Notebook(connector).save(subject, content)
                record_delivery(entry.id, connector)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                failures.add(connector.id)
            }
        }
    } finally {
        auto_saves.update { active ->
            if (failures.isEmpty() || entries.value.none { it.id == entry.id }) active - entry.id
            else active + (entry.id to AutoSave(failed = failures))
        }
    }
}

internal enum class ContentScope(val label: Int) {
    SUMMARY(R.string.summary_only), BOTH(R.string.summary_and_transcript), TRANSCRIPT(R.string.transcript_only);

    fun content(entry: Entry): String {
        require(!entry.unfinished)
        if (entry.feature != Feature.SUMMARY) return entry.text
        return when (this) {
            SUMMARY -> entry.text
            TRANSCRIPT -> entry.original
            BOTH -> "${entry.text}\n\n${entry.original}"
        }
    }
}

private fun read_event(source: BufferedSource, id: Int): JSONObject {
    var response: JSONObject? = null
    source.read_events { event ->
        response = JSONObject(event).takeIf { it.optInt("id", -1) == id }
        response != null
    }
    return checkNotNull(response)
}

internal class Notebook(private val connector: Connector) {
    private var session = ""
    private var sequence = 0
    private var version = PROTOCOL_VERSION

    private suspend fun request(method: String, parameters: JSONObject, notify: Boolean = false): JSONObject = withContext(Dispatchers.IO) {
        require(valid_endpoint(connector.endpoint))
        val id = ++sequence
        val payload = JSONObject().put("jsonrpc", "2.0").put("method", method).put("params", parameters)
        if (!notify) payload.put("id", id)
        val request = Request.Builder().url(connector.endpoint).header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", version).post(payload.toString().toRequestBody("application/json".toMediaType()))
        if (session.isNotBlank()) request.header("Mcp-Session-Id", session)
        val token = stored_key(connector.encrypted_key, connector.endpoint)
        if (token.isNotEmpty()) {
            if (connector.header.isBlank()) request.header("Authorization", "Bearer $token")
            else {
                require(connector.header.matches(Regex("[a-zA-Z0-9_-]+")) && connector.header.lowercase() !in reserved_headers)
                request.header(connector.header, token)
            }
        }
        val call = Services.client.newCall(request.build())
        suspendCancellableCoroutine { continuation ->
            continuation.invokeOnCancellation { call.cancel() }
            call.execute().use { response ->
                if (!response.isSuccessful) throw IOException("Connector returned ${response.code}")
                session = response.header("Mcp-Session-Id") ?: session
                val result = if (notify) JSONObject() else {
                    val body = response.body ?: throw IOException("Missing connector response")
                    val source = body.source()
                    val message = if (body.contentType()?.subtype == "event-stream") read_event(source, id) else {
                        if (source.request(MAX_RESPONSE_BYTES + 1)) throw IOException("Connector response too large")
                        JSONObject(source.readUtf8())
                    }
                    if (message.optInt("id", -1) != id || message.has("error")) throw IOException("Connector request failed")
                    message.getJSONObject("result")
                }
                continuation.resume(result)
            }
        }
    }

    private suspend fun start() {
        val client = JSONObject().put("name", "voxt-android").put("version", BuildConfig.VERSION_NAME)
        val handshake = request("initialize", JSONObject().put("clientInfo", client).put("capabilities", JSONObject()).put("protocolVersion", PROTOCOL_VERSION))
        version = handshake.getString("protocolVersion")
        require(version in listOf(PROTOCOL_VERSION, "2025-06-18", "2025-11-25"))
        request("notifications/initialized", JSONObject(), notify = true)
    }

    suspend fun discover(): List<NoteAction> {
        start()
        val actions = mutableListOf<NoteAction>()
        var cursor = ""
        repeat(MAX_TOOL_PAGES) {
            val parameters = JSONObject()
            if (cursor.isNotEmpty()) parameters.put("cursor", cursor)
            val result = request("tools/list", parameters)
            val tools = result.getJSONArray("tools")
            for (index in 0 until tools.length()) note_action(tools.getJSONObject(index))?.let(actions::add)
            cursor = result.optString("nextCursor")
            if (cursor.isEmpty()) return actions.distinctBy { it.name }
        }
        throw IOException("Too many connector tools")
    }

    suspend fun save(subject: String, text: String) {
        val action = requireNotNull(connector.action)
        val arguments = action.arguments(subject, text, connector.destination)
        start()
        val response = request("tools/call", JSONObject().put("name", action.name).put("arguments", arguments))
        val has_content = (response.optJSONArray("content")?.length() ?: 0) > 0 || response.optJSONObject("structuredContent") != null
        if (response.optBoolean("isError") || !has_content) throw IOException("Note was not saved")
    }
}
