#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

// Return 0 for a complete positioned read, including interrupted or partial reads.
inline int preadFull(int fd, void *buf, size_t bytes, off_t off) {
    auto *dst = static_cast<char *>(buf);
    while (bytes > 0) {
        ssize_t n = pread(fd, dst, bytes, off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (n == 0) return EIO;
        bytes -= (size_t)n;
        off += n;
        dst += n;
    }
    return 0;
}

inline float bf16_cpu(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

inline void readPleRow(int fd, uint64_t off, float *out) {
    uint16_t raw[128];
    int err = preadFull(fd, raw, sizeof(raw), (off_t)off);
    if (err) {
        fprintf(stderr, "[Qwen4 PLE] Read failed at byte %llu: %s\n",
                (unsigned long long)off, strerror(err));
        // A missing row cannot be repaired by the in-flight GPU forward pass.
        fflush(stderr);
        std::_Exit(EXIT_FAILURE);
    }
    for (int i = 0; i < 128; ++i) out[i] = bf16_cpu(raw[i]);
}
