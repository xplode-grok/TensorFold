#include "vk_session.h"

#include <stdio.h>
#include <string.h>

static int on_piece(void *user, const uint8_t *utf8, size_t len) {
    size_t *n = (size_t *)user;
    (void)utf8;
    *n += len;
    return 0;
}

int main(void) {
    tf_vk_stats stats;
    tf_vk_piece_fn cb = on_piece;
    size_t n = 0;
    memset(&stats, 0, sizeof(stats));
    if (sizeof(tf_vk_session *) == 0) return 1;
    if (cb == NULL) return 1;
    /* Runtime calls need the aarch64 Android .so, which this host cannot load. */
    (void)tf_vk_open;
    (void)tf_vk_chat;
    (void)tf_vk_reset;
    (void)tf_vk_close;
    (void)tf_vk_session_stop;
    (void)tf_vk_chat_generate_messages;
    (void)tf_chat_generate_messages;
    (void)tf_chat_generate;
    (void)tf_vk_chat_stop;
    (void)tf_chat_stop;
    (void)on_piece(&n, (const uint8_t *)"x", 1);
    if (stats.cache_hit != NULL && stats.cache_hit[0] == '\0') return 1;
    return 0;
}
