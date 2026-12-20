#ifndef QWEN4_HTTP_SERVER_H
#define QWEN4_HTTP_SERVER_H

#include "qwen4_model.h"
#include "tokenizer.h"

typedef struct {
    const char    *host;
    int            port;
    int            default_max_tokens;
    Q4ThinkEffort  default_effort;
    int            default_think_budget;
    Q4SampleParams default_sp;
} Q4HttpConfig;

/* Blocking HTTP OpenAI-compatible server loop (/v1/models, /v1/chat/completions, /health).
 * Uses zero-dependency POSIX sockets + SSE streaming + Qwen4 official tool-calling template.
 * Returns 0 on clean shutdown, -1 on bind/socket error. */
int q4_http_serve(Q4Model *m, const Q4HttpConfig *cfg);

#endif /* QWEN4_HTTP_SERVER_H */
