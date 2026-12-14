// One process, N turns, over the same C ABI an app calls. Each turn sends the whole chat.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

extern int tf_vk_chat_generate_messages(const char *model, const uint8_t *messages, size_t len,
    void (*cb)(void *, const uint8_t *, size_t), void *ctx);

#define BLOB_MAX (1u << 20)
#define BLOBS_TOTAL_MAX (8u << 20)
#define REPLY_MAX (8u << 20)

static char *reply;
static size_t reply_len;
static size_t reply_cap;
static int reply_oom;
static int reply_capped;
static size_t blobs_total;

static void on_tok(void *opaque, const uint8_t *bytes, size_t n) {
    size_t chunk;
    size_t new_len;
    (void)opaque;
    if (reply_oom || reply_capped) return;
    // The callback passes the whole reply. The new piece is the suffix past reply_len.
    if (n >= reply_len) {
        chunk = n - reply_len;
        if (chunk > REPLY_MAX - reply_len) {
            reply_capped = 1;
            return;
        }
        new_len = reply_len + chunk;
    } else if (n > REPLY_MAX) {
        reply_capped = 1;
        return;
    } else {
        new_len = n;
    }
    if (new_len + 1 > reply_cap) {
        size_t cap = reply_cap ? reply_cap * 2 : 4096;
        char *grown;
        while (cap < new_len + 1) cap *= 2;
        grown = (char *)realloc(reply, cap);
        if (!grown) {
            reply_oom = 1;
            return;
        }
        reply = grown;
        reply_cap = cap;
    }
    memcpy(reply, bytes, new_len);
    reply[new_len] = 0;
    reply_len = new_len;
}

static int read_u32(FILE *f, uint32_t *out) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) return -1;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 0;
}

static char *read_blob(FILE *f) {
    uint32_t n = 0;
    char *s;
    if (read_u32(f, &n) != 0) return NULL;
    if (n > BLOB_MAX || blobs_total > BLOBS_TOTAL_MAX || (size_t)n > BLOBS_TOTAL_MAX - blobs_total) return NULL;
    s = (char *)malloc((size_t)n + 1);
    if (!s) return NULL;
    if (n && fread(s, 1, n, f) != n) {
        free(s);
        return NULL;
    }
    s[n] = 0;
    blobs_total += n;
    return s;
}

static int append_raw(char **buf, size_t *len, size_t *cap, const char *s);

static int append_json_str(char **buf, size_t *len, size_t *cap, const char *s) {
    const unsigned char *p;
    if (append_raw(buf, len, cap, "\"") != 0) return -1;
    for (p = (const unsigned char *)s; *p; p++) {
        char tmp[8];
        const char *add = tmp;
        size_t n = 1;
        if (*p == '"' || *p == '\\') {
            tmp[0] = '\\';
            tmp[1] = (char)*p;
            n = 2;
        } else if (*p == '\n') {
            add = "\\n";
            n = 2;
        } else if (*p == '\r') {
            add = "\\r";
            n = 2;
        } else if (*p == '\t') {
            add = "\\t";
            n = 2;
        } else if (*p < 0x20) {
            n = (size_t)snprintf(tmp, sizeof tmp, "\\u%04x", (unsigned)*p);
        } else {
            tmp[0] = (char)*p;
        }
        if (*len + n + 1 > *cap) {
            size_t c = *cap ? *cap * 2 : 4096;
            char *grown;
            while (c < *len + n + 1) c *= 2;
            grown = (char *)realloc(*buf, c);
            if (!grown) return -1;
            *buf = grown;
            *cap = c;
        }
        memcpy(*buf + *len, add, n);
        *len += n;
        (*buf)[*len] = 0;
    }
    return append_raw(buf, len, cap, "\"");
}

static int append_raw(char **buf, size_t *len, size_t *cap, const char *s) {
    size_t n = strlen(s);
    if (*len + n + 1 > *cap) {
        size_t c = *cap ? *cap * 2 : 4096;
        char *grown;
        while (c < *len + n + 1) c *= 2;
        grown = (char *)realloc(*buf, c);
        if (!grown) return -1;
        *buf = grown;
        *cap = c;
    }
    memcpy(*buf + *len, s, n + 1);
    *len += n;
    return 0;
}

static void free_turns(char *system_text, char **users, char **assistants, uint32_t nusers) {
    uint32_t i;
    free(system_text);
    if (users) {
        for (i = 0; i < nusers; i++) free(users[i]);
        free(users);
    }
    if (assistants) {
        for (i = 0; i < nusers; i++) free(assistants[i]);
        free(assistants);
    }
}

int main(int argc, char **argv) {
    FILE *f = NULL;
    char *system_text = NULL;
    char **users = NULL;
    char **assistants = NULL;
    char *json = NULL;
    uint32_t nusers = 0;
    uint32_t i;
    int rc_out = 0;
    const char *model;
    if (argc != 3) {
        fprintf(stderr, "usage: fold8-vk-baseline <model_dir> <turns.bin>\n");
        return 2;
    }
    model = argv[1];
    f = fopen(argv[2], "rb");
    if (!f) {
        perror(argv[2]);
        return 2;
    }
    system_text = read_blob(f);
    if (!system_text) {
        fprintf(stderr, "turns file: missing system blob\n");
        rc_out = 2;
        goto done;
    }
    if (read_u32(f, &nusers) != 0 || nusers == 0 || nusers > 64) {
        fprintf(stderr, "turns file: bad count\n");
        rc_out = 2;
        goto done;
    }
    users = (char **)calloc(nusers, sizeof(char *));
    assistants = (char **)calloc(nusers, sizeof(char *));
    if (!users || !assistants) {
        rc_out = 1;
        goto done;
    }
    for (i = 0; i < nusers; i++) {
        users[i] = read_blob(f);
        if (!users[i]) {
            fprintf(stderr, "turns file: short read at turn %u\n", i + 1);
            rc_out = 2;
            goto done;
        }
    }
    fclose(f);
    f = NULL;

    for (i = 0; i < nusers; i++) {
        size_t len = 0, cap = 0;
        uint32_t k;
        int rc;
        reply_len = 0;
        reply_oom = 0;
        reply_capped = 0;
        json = NULL;
        len = 0;
        cap = 0;
        if (append_raw(&json, &len, &cap, "[") != 0) {
            rc_out = 1;
            goto done;
        }
        if (system_text[0]) {
            if (append_raw(&json, &len, &cap, "{\"role\":\"system\",\"content\":") != 0 ||
                append_json_str(&json, &len, &cap, system_text) != 0 ||
                append_raw(&json, &len, &cap, "}") != 0) {
                rc_out = 1;
                goto done;
            }
        }
        for (k = 0; k <= i; k++) {
            if ((len > 1 && append_raw(&json, &len, &cap, ",") != 0) ||
                append_raw(&json, &len, &cap, "{\"role\":\"user\",\"content\":") != 0 ||
                append_json_str(&json, &len, &cap, users[k]) != 0 ||
                append_raw(&json, &len, &cap, "}") != 0) {
                rc_out = 1;
                goto done;
            }
            if (k < i && assistants[k]) {
                if (append_raw(&json, &len, &cap, ",{\"role\":\"assistant\",\"content\":") != 0 ||
                    append_json_str(&json, &len, &cap, assistants[k]) != 0 ||
                    append_raw(&json, &len, &cap, "}") != 0) {
                    rc_out = 1;
                    goto done;
                }
            }
        }
        if (append_raw(&json, &len, &cap, "]") != 0) {
            rc_out = 1;
            goto done;
        }
        fprintf(stderr, "BASELINE_TURN %u bytes %zu\n", i + 1, len);
        rc = tf_vk_chat_generate_messages(model, (const uint8_t *)json, len, on_tok, NULL);
        free(json);
        json = NULL;
        fprintf(stdout, "=== TURN %u rc %d ===\n", i + 1, rc);
        if (reply && reply_len) fwrite(reply, 1, reply_len, stdout);
        fputc('\n', stdout);
        fflush(stdout);
        if (reply_capped) {
            fprintf(stderr, "reply cap exceeded\n");
            rc_out = 1;
            goto done;
        }
        if (reply_oom) {
            fprintf(stderr, "reply allocation failed\n");
            rc_out = 1;
            goto done;
        }
        if (rc != 0) {
            rc_out = rc;
            goto done;
        }
        assistants[i] = reply ? strdup(reply) : strdup("");
        if (!assistants[i]) {
            rc_out = 1;
            goto done;
        }
    }
done:
    if (f) fclose(f);
    free(json);
    free(reply);
    free_turns(system_text, users, assistants, nusers);
    return rc_out;
}
