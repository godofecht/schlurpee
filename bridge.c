#include <stdint.h>

typedef int32_t (*Callback)(const char *, const char *, int32_t, int32_t);

int32_t slurpInvoke(int64_t context, const char *operation, const char *value, int32_t a, int32_t b)
{
    return ((Callback)(intptr_t)context)(operation, value, a, b);
}
