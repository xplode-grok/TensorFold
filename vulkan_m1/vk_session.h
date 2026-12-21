#ifndef TF_VK_SESSION_H
#define TF_VK_SESSION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tf_vk_session tf_vk_session;

/* piece_cb receives a UTF-8 delta. Nonzero return stops generation. */
typedef int (*tf_vk_piece_fn)(void *user, const uint8_t *utf8, size_t len);

typedef struct tf_vk_stats {
    double ttft_ms;
    uint32_t prompt_tokens;
    uint32_t reused_tokens;
    uint32_t context_tokens;
    double prefill_tps;
    double decode_tps;
    const char *cache_hit;
    uint32_t snapshot_count;
    uint64_t snapshot_bytes;
    uint64_t expert_hits;
    uint64_t expert_misses;
    uint64_t peak_rss_kb;
    const char *error_name;
} tf_vk_stats;

/* Session lifetime is single-owner. Do not call tf_vk_close while another thread is in
   tf_vk_chat, tf_vk_reset, or tf_vk_session_stop. tf_vk_session_stop only sets a flag and
   must not race tf_vk_close. context and opts max_ctx clamp to 256..4096. NULL model_dir
   returns NULL. */
tf_vk_session *tf_vk_open(const char *model_dir, uint32_t context, const char *opts_json, tf_vk_stats *stats);
int tf_vk_chat(tf_vk_session *session, const uint8_t *text, size_t len, int max_new, float temperature,
               tf_vk_piece_fn piece_cb, void *user, tf_vk_stats *stats);
int tf_vk_reset(tf_vk_session *session);
void tf_vk_close(tf_vk_session *session);
void tf_vk_session_stop(tf_vk_session *session);

/* Existing ABI, unchanged. */
int tf_vk_chat_generate_messages(const char *model_dir, const uint8_t *messages_json, size_t len,
                                 void (*callback)(void *, const uint8_t *, size_t), void *ctx);
int tf_chat_generate_messages(const char *model_dir, const uint8_t *messages_json, size_t len,
                              void (*callback)(void *, const uint8_t *, size_t), void *ctx);
int tf_chat_generate(const char *model_dir, const uint8_t *prompt, size_t len,
                     void (*callback)(void *, const uint8_t *, size_t), void *ctx);
void tf_vk_chat_stop(void);
void tf_chat_stop(void);

#ifdef __cplusplus
}
#endif

#endif
