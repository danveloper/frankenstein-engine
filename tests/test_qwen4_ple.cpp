#include "../engines/qwen4/ple_ssd.h"

#include <cassert>
#include <sys/wait.h>

int main() {
    char path[] = "/tmp/frankenstein-ple.XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    unlink(path);

    uint16_t row[128];
    for (auto &value : row) value = 0x3f80; // BF16 1.0
    assert(pwrite(fd, row, sizeof(row), 16) == sizeof(row));

    float values[128];
    readPleRow(fd, 16, values);
    for (float value : values) assert(value == 1.0f);

    assert(ftruncate(fd, 16 + sizeof(row) - 1) == 0);
    assert(preadFull(fd, row, sizeof(row), 16) == EIO);
    assert(preadFull(-1, row, sizeof(row), 16) == EBADF);

    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        readPleRow(fd, 16, values);
        std::_Exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
    close(fd);
}
