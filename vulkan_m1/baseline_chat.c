// One process, N turns, over the same C ABI an app calls. Each turn sends the whole chat.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

extern int tf_vk_chat_generate_messages(const char *model, const uint8_t *messages, size_t len,
    void (*cb)(void *, const uint8_t *, size_t), void *ctx);

static char *reply;
static size_t reply_len;
static size_t reply_cap;

static void on_tok(void *opaque, const uint8_t *bytes, size_t n) {
    (void)opaque;
    if (n + 1 > reply_cap) {
        size_t cap = reply_cap ? reply_cap * 2 : 4096;
        while (cap < n + 1) cap *= 2;
        char *grown = (char *)realloc(reply, cap);
        if (!grown) return;
        reply = grown;
        reply_cap = cap;
    }
    memcpy(reply, bytes, n);
    reply[n] = 0;
    reply_len = n;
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
    s = (char *)malloc((size_t)n + 1);
    if (!s) return NULL;
    if (n && fread(s, 1, n, f) != n) {
        free(s);
        return NULL;
    }
    s[n] = 0;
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
            n = (size_t)snprintf(tmp, sizeof tmp, "\\u%04x", *p);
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

int main(int argc, char **argv) {
    FILE *f;
    char *system_text = NULL;
    char **users = NULL;
    char **assistants = NULL;
    uint32_t nusers = 0;
    uint32_t i;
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
        fclose(f);
        return 2;
    }
    if (read_u32(f, &nusers) != 0 || nusers == 0 || nusers > 64) {
        fprintf(stderr, "turns file: bad count\n");
        free(system_text);
        fclose(f);
        return 2;
    }
    users = (char **)calloc(nusers, sizeof(char *));
    assistants = (char **)calloc(nusers, sizeof(char *));
    if (!users || !assistants) return 1;
    for (i = 0; i < nusers; i++) {
        users[i] = read_blob(f);
        if (!users[i]) {
            fprintf(stderr, "turns file: short read at turn %u\n", i + 1);
            fclose(f);
            return 2;
        }
    }
    fclose(f);

    for (i = 0; i < nusers; i++) {
        char *json = NULL;
        size_t len = 0, cap = 0;
        uint32_t k;
        int rc;
        reply_len = 0;
        if (append_raw(&json, &len, &cap, "[") != 0) return 1;
        if (system_text[0]) {
            if (append_raw(&json, &len, &cap, "{\"role\":\"system\",\"content\":") != 0) return 1;
            if (append_json_str(&json, &len, &cap, system_text) != 0) return 1;
            if (append_raw(&json, &len, &cap, "}") != 0) return 1;
        }
        for (k = 0; k <= i; k++) {
            if (len > 1 && append_raw(&json, &len, &cap, ",") != 0) return 1;
            if (append_raw(&json, &len, &cap, "{\"role\":\"user\",\"content\":") != 0) return 1;
            if (append_json_str(&json, &len, &cap, users[k]) != 0) return 1;
            if (append_raw(&json, &len, &cap, "}") != 0) return 1;
            if (k < i && assistants[k]) {
                if (append_raw(&json, &len, &cap, ",{\"role\":\"assistant\",\"content\":") != 0) return 1;
                if (append_json_str(&json, &len, &cap, assistants[k]) != 0) return 1;
                if (append_raw(&json, &len, &cap, "}") != 0) return 1;
            }
        }
        if (append_raw(&json, &len, &cap, "]") != 0) return 1;
        fprintf(stderr, "BASELINE_TURN %u bytes %zu\n", i + 1, len);
        rc = tf_vk_chat_generate_messages(model, (const uint8_t *)json, len, on_tok, NULL);
        free(json);
        fprintf(stdout, "=== TURN %u rc %d ===\n", i + 1, rc);
        if (reply && reply_len) fwrite(reply, 1, reply_len, stdout);
        fputc('\n', stdout);
        fflush(stdout);
        if (rc != 0) return rc;
        assistants[i] = reply ? strdup(reply) : strdup("");
        if (!assistants[i]) return 1;
    }
    free(reply);
    free(system_text);
    for (i = 0; i < nusers; i++) {
        free(users[i]);
        free(assistants[i]);
    }
    free(users);
    free(assistants);
    return 0;
}
