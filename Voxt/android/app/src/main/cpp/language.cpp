#include <jni.h>
#include <llama.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {
constexpr int kContextTokens = 4096;
constexpr int kBatchTokens = 256;
constexpr int kThreads = 4;
constexpr int kPreviewTokens = 4;
std::once_flag initialized;
std::atomic<jlong> cancelled_id{0};

bool cancelled(void *request) {
  return cancelled_id.load() == *static_cast<jlong *>(request);
}

std::string generate(const std::string &path, const std::string &prompt,
                     int limit, jlong request,
                     const std::function<bool(const std::string &)> &preview) {
  std::call_once(initialized, [] {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
  });
  auto parameters = llama_model_default_params();
  parameters.n_gpu_layers = 0;
  parameters.load_mode = LLAMA_LOAD_MODE_MMAP;
  parameters.progress_callback = [](float, void *data) {
    return !cancelled(data);
  };
  parameters.progress_callback_user_data = &request;
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
      llama_model_load_from_file(path.c_str(), parameters), llama_model_free);
  if (!model || cancelled(&request))
    return {};

  const auto *vocabulary = llama_model_get_vocab(model.get());
  std::vector<llama_token> tokens(kContextTokens);
  int count = llama_tokenize(vocabulary, prompt.data(), prompt.size(),
                             tokens.data(), tokens.size(), false, true);
  if (count <= 0 || limit <= 0 || count + limit > kContextTokens)
    return {};
  auto settings = llama_context_default_params();
  settings.n_ctx = kContextTokens;
  settings.n_batch = kBatchTokens;
  settings.n_ubatch = kBatchTokens;
  settings.n_threads = settings.n_threads_batch = kThreads;
  settings.abort_callback = cancelled;
  settings.abort_callback_data = &request;
  std::unique_ptr<llama_context, decltype(&llama_free)> context(
      llama_init_from_model(model.get(), settings), llama_free);
  if (!context)
    return {};
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
      llama_batch_ext_init(context.get()), llama_batch_ext_free);
  std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
      llama_sampler_init_greedy(), llama_sampler_free);
  if (!batch || !sampler)
    return {};

  std::string result;
  int offset = 0;
  while (offset < count + limit) {
    if (cancelled(&request))
      return {};
    llama_batch_ext_clear(batch.get());
    const int end =
        offset < count ? std::min(offset + kBatchTokens, count) : offset + 1;
    int index = -1;
    for (int i = offset; i < end; ++i) {
      index = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
      if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &i))
        return {};
    }
    if (!llama_batch_ext_set_output_logits(batch.get(), index, true) ||
        llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) !=
            0)
      return {};
    offset = end;
    if (offset < count)
      continue;
    const llama_token token =
        llama_sampler_sample(sampler.get(), context.get(), -1);
    if (llama_vocab_is_eog(vocabulary, token))
      return result;
    if (offset >= count + limit)
      break;
    char piece[1024];
    const int length =
        llama_token_to_piece(vocabulary, token, piece, sizeof(piece), 0, false);
    if (length <= 0)
      return {};
    result.append(piece, length);
    if (preview && (offset - count + 1) % kPreviewTokens == 0 &&
        !preview(result))
      return {};
    tokens[offset] = token;
  }
  return {};
}
} // namespace

extern "C" JNIEXPORT void JNICALL
Java_org_sglang_voxt_LocalLanguage_cancel(JNIEnv *, jobject, jlong request) {
  cancelled_id.store(request);
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_org_sglang_voxt_LocalLanguage_generate(JNIEnv *env, jobject,
                                            jstring filename, jbyteArray input,
                                            jint limit, jlong request,
                                            jobject listener) {
  try {
    const char *path = env->GetStringUTFChars(filename, nullptr);
    if (!path)
      return nullptr;
    const std::string model_path(path);
    env->ReleaseStringUTFChars(filename, path);
    std::string prompt(env->GetArrayLength(input), '\0');
    env->GetByteArrayRegion(input, 0, prompt.size(),
                            reinterpret_cast<jbyte *>(prompt.data()));
    if (env->ExceptionCheck())
      return nullptr;
    std::function<bool(const std::string &)> preview;
    if (listener) {
      auto listener_class = env->GetObjectClass(listener);
      if (!listener_class)
        return nullptr;
      auto update = env->GetMethodID(listener_class, "update", "([B)V");
      if (!update)
        return nullptr;
      preview = [env, listener, update](const std::string &draft) {
        auto bytes = env->NewByteArray(draft.size());
        if (!bytes)
          return false;
        env->SetByteArrayRegion(bytes, 0, draft.size(),
                                reinterpret_cast<const jbyte *>(draft.data()));
        if (!env->ExceptionCheck())
          env->CallVoidMethod(listener, update, bytes);
        env->DeleteLocalRef(bytes);
        return !env->ExceptionCheck();
      };
    }
    const std::string result =
        generate(model_path, prompt, limit, request, preview);
    if (env->ExceptionCheck())
      return nullptr;
    auto output = env->NewByteArray(result.size());
    if (output)
      env->SetByteArrayRegion(output, 0, result.size(),
                              reinterpret_cast<const jbyte *>(result.data()));
    return output;
  } catch (const std::exception &) {
    return nullptr;
  }
}
