package org.sglang.voxt

import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.storage.StorageManager
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.transformLatest
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.yield
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.concurrent.TimeUnit
import kotlin.coroutines.resume

private const val SPEECH_URL = "https://huggingface.co/thieunv-asilla/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/69eb686fd94a4a865bb5340a3d6ac0d7f1fec0d5/"
private const val LANGUAGE_URL = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/"
private const val LANGUAGE_ASSET = "language/qwen35-08.gguf"
private const val TRANSFER_BYTES = 8L * 1024 * 1024
private const val FREE_SPACE_RESERVE_BYTES = 64L * 1024 * 1024
private const val TRANSFER_TRIES = 3
private val TOKENIZER_FILES = listOf("merges.txt", "vocab.json", "tokenizer_config.json")

internal data class ModelFile(val name: String, val bytes: Long, val sha256: String, val base: String) {
    fun url(mirror: Boolean): HttpUrl {
        val url = (base + name).toHttpUrl()
        return if (mirror && url.host == "huggingface.co") url.newBuilder().host("hf-mirror.com").build() else url
    }
}

internal enum class Download(val files: List<ModelFile>) {
    SPEECH(listOf(
        ModelFile("conv_frontend.onnx", 48080441, "3cb27a9fe94d95c938e476f2012b21aba2ec0bfceef33b0e58acd208946bafdd", SPEECH_URL),
        ModelFile("encoder.int8.onnx", 314222162, "a5deedae034ece715de8ed204378d8c77f889af3a60c2566581135e84cced7cd", SPEECH_URL),
        ModelFile("decoder.int8.onnx", 2037458645, "c43c853fa6e97d08365cb8a5502b360b595cd43c00dc60e4d8ca7cc18cad460b", SPEECH_URL),
    )),
    LANGUAGE(listOf(
        ModelFile("Qwen3-4B-Q4_K_M.gguf", 2497280256, "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5", LANGUAGE_URL),
    )),
}

internal data class ModelProgress(
    val installed: Boolean = false,
    val percent: Int? = null,
    val error: Int? = null,
    val partial: Boolean = false,
    val waiting: Int? = null,
)

internal enum class DownloadNetwork { OFFLINE, METERED, UNMETERED }

private fun ConnectivityManager.download_network(): Flow<DownloadNetwork> = callbackFlow {
    val callback = object : ConnectivityManager.NetworkCallback() {
        override fun onCapabilitiesChanged(network: Network, capabilities: NetworkCapabilities) {
            trySend(when {
                !capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED) -> DownloadNetwork.OFFLINE
                capabilities.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> DownloadNetwork.METERED
                capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) -> DownloadNetwork.UNMETERED
                else -> DownloadNetwork.METERED
            })
        }

        override fun onLost(network: Network) {
            trySend(DownloadNetwork.OFFLINE)
        }
    }
    trySend(DownloadNetwork.OFFLINE)
    registerDefaultNetworkCallback(callback)
    awaitClose { unregisterNetworkCallback(callback) }
}

@OptIn(ExperimentalCoroutinesApi::class)
internal suspend fun download_when_allowed(
    network: Flow<DownloadNetwork>, allow_metered: Flow<Boolean>, waiting: (Int) -> Unit, transfer: suspend () -> Unit,
) {
    network.combine(allow_metered) { connection, allowed ->
        when {
            connection == DownloadNetwork.OFFLINE -> R.string.waiting_network
            connection == DownloadNetwork.METERED && !allowed -> R.string.waiting_wifi
            else -> null
        }
    }.distinctUntilChanged().transformLatest { reason ->
        if (reason != null) waiting(reason) else {
            // Let the network collector cancel a blocking transfer as soon as the policy changes.
            yield()
            transfer()
            emit(Unit)
        }
    }.first()
}

internal suspend fun download_file(
    client: OkHttpClient, model: ModelFile, directory: File, mirror: Boolean, progress: (Long) -> Unit,
) {
    val final = File(directory, model.name)
    val partial = File(directory, "${model.name}.part")
    val context = currentCoroutineContext()
    if (final.length() == model.bytes) return
    if (partial.length() > model.bytes) partial.delete()
    val url = model.url(mirror)
    val buffer = ByteArray(256 * 1024)
    while (partial.length() < model.bytes) {
        context.ensureActive()
        val start = partial.length()
        val end = minOf(start + TRANSFER_BYTES, model.bytes) - 1
        val request = Request.Builder().url(url).header("Range", "bytes=$start-$end").build()
        val call = client.newCall(request)
        suspendCancellableCoroutine { continuation ->
            continuation.invokeOnCancellation { call.cancel() }
            try {
                call.execute().use { response ->
                    if (response.code != 206 || response.header("Content-Range") != "bytes $start-$end/${model.bytes}") {
                        throw IOException("Unexpected download range")
                    }
                    val input = response.body?.byteStream() ?: throw IOException("Empty model download")
                    FileOutputStream(partial, true).use { output ->
                        var written = start
                        while (written <= end) {
                            context.ensureActive()
                            val count = input.read(buffer, 0, minOf(buffer.size.toLong(), end + 1 - written).toInt())
                            if (count < 0) throw IOException("Incomplete model download")
                            output.write(buffer, 0, count)
                            written += count
                            progress(written)
                        }
                    }
                }
                continuation.resume(Unit)
            } catch (failure: IOException) {
                context.ensureActive()
                throw failure
            }
        }
    }
    val digest = MessageDigest.getInstance("SHA-256")
    partial.inputStream().use { input ->
        while (true) {
            context.ensureActive()
            val count = input.read(buffer)
            if (count < 0) break
            digest.update(buffer, 0, count)
        }
    }
    if (digest.digest().joinToString("") { "%02x".format(it) } != model.sha256) {
        partial.delete()
        throw IOException("Model verification failed")
    }
    if (!partial.renameTo(final)) throw IOException("Cannot install model")
}

internal class ModelPack(private val app: Voxt, val directory: File, private val files: List<ModelFile>) {
    private val needs_tokenizer = files.any { it.name.endsWith(".onnx") }
    private var transfer: Job? = null
    val progress = MutableStateFlow(status())
    val downloading get() = transfer?.isCompleted == false

    fun status(): ModelProgress {
        val ready = files.all { File(directory, it.name).length() == it.bytes } &&
            (!needs_tokenizer || TOKENIZER_FILES.all { File(directory, "tokenizer/$it").length() > 0 })
        return ModelProgress(installed = ready, partial = !ready && directory.exists())
    }

    fun language_file(): File {
        val file = File(directory, files.single { it.name.endsWith(".gguf") }.name)
        if (!progress.value.installed || !file.isFile) throw IOException("Language model unavailable")
        return file
    }

    fun pause() = transfer?.cancel()

    fun start() {
        if (downloading || progress.value.installed) return
        progress.value = ModelProgress(percent = 0)
        transfer = app.scope.launch(Dispatchers.IO) {
            var problem: Int? = null
            try {
                if (!directory.isDirectory && !directory.mkdirs()) throw IOException("Cannot create model directory")
                val total = files.sumOf { it.bytes }
                val present = files.sumOf { file ->
                    if (File(directory, file.name).length() == file.bytes) file.bytes
                    else File(directory, "${file.name}.part").length().coerceAtMost(file.bytes)
                }
                val storage = app.getSystemService(StorageManager::class.java)
                if (storage.getAllocatableBytes(storage.getUuidForPath(directory)) < total - present + FREE_SPACE_RESERVE_BYTES) {
                    problem = R.string.storage_error
                    return@launch
                }
                progress.value = ModelProgress(percent = (present * 100 / total).toInt())
                val connectivity = app.getSystemService(ConnectivityManager::class.java)
                val allowed = app.preferences.map { it.allow_metered_downloads }
                download_when_allowed(connectivity.download_network(), allowed, { reason ->
                    progress.update { it.copy(waiting = reason) }
                }) {
                    progress.update { it.copy(waiting = null) }
                    var complete = 0L
                    for (file in files) {
                        var attempts = 0
                        while (true) {
                            try {
                                download_file(app.models.client, file, directory, app.preferences.value.use_model_mirror) { bytes ->
                                    val percent = ((complete + bytes) * 100 / total).toInt()
                                    if (percent != progress.value.percent) progress.value = ModelProgress(percent = percent)
                                }
                                break
                            } catch (failure: IOException) {
                                currentCoroutineContext().ensureActive()
                                if (++attempts >= TRANSFER_TRIES) throw failure
                                delay(1000L * attempts)
                            }
                        }
                        complete += file.bytes
                    }
                }
                if (needs_tokenizer) {
                    val tokenizer = File(directory, "tokenizer")
                    tokenizer.mkdirs()
                    for (name in TOKENIZER_FILES) {
                        val partial = File(tokenizer, "$name.part")
                        app.assets.open("qwen/tokenizer/$name").use { input -> partial.outputStream().use { input.copyTo(it) } }
                        if (!partial.renameTo(File(tokenizer, name))) throw IOException("Cannot install tokenizer")
                    }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: IOException) {
                problem = R.string.download_error
            } finally {
                progress.value = status().copy(error = problem)
            }
        }
    }
}

internal class ModelStore(private val app: Voxt) {
    val client by lazy { OkHttpClient.Builder().readTimeout(90, TimeUnit.SECONDS).followSslRedirects(false).build() }
    private val assets = Mutex()
    private val root = File(app.noBackupFilesDir, "models")
    private val optional = Download.entries.associateWith { ModelPack(app, File(root, it.name), it.files) }
    val initial = ModelPack(app, File(app.noBackupFilesDir, "offline-v1"), if (!BuildConfig.LITE) emptyList() else {
        val manifest = JSONArray(app.assets.open("first-launch.json").bufferedReader().use { it.readText() })
        List(manifest.length()) { index ->
            val entry = manifest.getJSONObject(index)
            ModelFile(entry.getString("name"), entry.getLong("bytes"), entry.getString("sha256"), entry.getString("base"))
        }
    })

    operator fun get(model: Download) = optional.getValue(model)

    fun can_write(model: LanguageModel): Boolean = when (model) {
        LanguageModel.SMALL -> initial.progress.value.installed
        LanguageModel.LARGE -> get(Download.LANGUAGE).progress.value.installed
        LanguageModel.SERVICE -> true
    }

    suspend fun language_file(model: LanguageModel): File = withContext(Dispatchers.IO) {
        when {
            model == LanguageModel.LARGE -> get(Download.LANGUAGE).language_file()
            BuildConfig.LITE -> initial.language_file()
            else -> assets.withLock {
                val file = File(root, "qwen35-08-bd258782.gguf")
                val size = app.assets.openFd(LANGUAGE_ASSET).use { it.length }
                if (file.length() != size) {
                    root.mkdirs()
                    val temporary = File(root, "${file.name}.part")
                    app.assets.open(LANGUAGE_ASSET).use { input -> temporary.outputStream().use { input.copyTo(it, 256 * 1024) } }
                    if (temporary.length() != size || !temporary.renameTo(file)) throw IOException("Cannot prepare language model")
                }
                file
            }
        }
    }

    fun remove(model: Download) {
        val pack = get(model)
        if (pack.downloading) return
        val settings = app.preferences.value
        when (model) {
            Download.SPEECH -> app.save(settings.copy(
                speech_model = if (settings.speech_model == SpeechModel.LARGE) SpeechModel.SMALL else settings.speech_model,
                recording_model = if (settings.recording_model == SpeechModel.LARGE) SpeechModel.SMALL else settings.recording_model))
            Download.LANGUAGE -> app.save(settings.copy(
                language_model = if (settings.language_model == LanguageModel.LARGE) LanguageModel.SMALL else settings.language_model,
                summary_model = if (settings.summary_model == LanguageModel.LARGE) LanguageModel.SMALL else settings.summary_model))
        }
        val error = if (pack.directory.deleteRecursively()) null else R.string.storage_error
        pack.progress.value = pack.status().copy(error = error)
    }
}
