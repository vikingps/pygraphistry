// Preserve the publisher's URL bytes and index starts in publisher node order.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <zlib.h>
#include <sys/statvfs.h>

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    auto gz = gzopen(argv[1], "rb");
    auto raw = std::fopen(argv[2], "wb"), idx = std::fopen(argv[3], "wb");
    if (!gz || !raw || !idx) throw std::runtime_error("open");
    std::vector<char> buf(1 << 20);
    std::vector<uint64_t> offsets; offsets.reserve(100000);
    uint64_t pos = 0, lines = 0;
    offsets.push_back(0);
    char last = '\n';
    int len;
    while ((len = gzread(gz, buf.data(), buf.size())) > 0) {
        if (std::fwrite(buf.data(), 1, len, raw) != (size_t)len) throw std::runtime_error("URL write");
        for (int i = 0; i < len; i++) if (buf[i] == '\n') { offsets.push_back(pos + i + 1); lines++; }
        if ((pos >> 26) != ((pos + len) >> 26)) {
            struct statvfs fs;
            if (statvfs(argv[2], &fs) || fs.f_bavail * uint64_t(fs.f_frsize) < (21ULL << 30))
                throw std::runtime_error("storage reserve reached");
        }
        pos += len; last = buf[len-1];
        if (std::fwrite(offsets.data(), 8, offsets.size(), idx) != offsets.size()) throw std::runtime_error("offset write");
        offsets.clear();
    }
    if (len < 0 || last != '\n' || lines != std::stoull(argv[4])) throw std::runtime_error("unexpected URL rows");
    if (gzclose(gz) || std::fclose(raw) || std::fclose(idx)) throw std::runtime_error("close");
    std::cout << "{\"url_bytes\":" << pos << ",\"nodes\":" << lines << "}\n";
}
