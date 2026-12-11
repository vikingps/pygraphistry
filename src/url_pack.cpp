// Exact random access to one URL using its suffix and its group's first URL.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc!=3) return 2;
    namespace fs=std::filesystem;
    fs::path dir(argv[1]);
    int stride=std::stoi(argv[2]);
    if (stride!=16) throw std::runtime_error("expected format group size 16");
    if (fs::exists(dir/"urlpack.complete")) throw std::runtime_error("existing URL representation");
    auto started=std::chrono::steady_clock::now();
    std::ifstream input(dir/"urls.bin",std::ios::binary);
    std::ofstream offsets(dir/"suffix.u64",std::ios::binary), prefix(dir/"prefix.u16",std::ios::binary);
    std::ofstream suffix(dir/"suffix.bin",std::ios::binary);
    if (!input||!offsets||!prefix||!suffix) throw std::runtime_error("open");
    std::string line,base;
    uint64_t count=0, size=0, total=0;
    offsets.write(reinterpret_cast<const char*>(&size),8);
    while (std::getline(input,line)) {
        uint16_t len=0;
        if (count%stride==0) base=line;
        else {
            size_t limit=std::min<size_t>(65535,std::min(line.size(),base.size()));
            while (len<limit && base[len]==line[len]) ++len;
        }
        total+=line.size();
        size+=line.size()-len;
        prefix.write(reinterpret_cast<const char*>(&len),2);
        offsets.write(reinterpret_cast<const char*>(&size),8);
        suffix.write(line.data()+len,line.size()-len);
        if (++count%1000000==0 && fs::space(dir).available<(21ULL<<30))
            throw std::runtime_error("storage reserve reached");
    }
    prefix.close();offsets.close();suffix.close();
    if (!input.eof()||!prefix||!offsets||!suffix||count!=fs::file_size(dir/"url.u64")/8-1)
        throw std::runtime_error("incomplete URL representation");
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::ofstream receipt(dir/"urlpack.complete");
    receipt<<"{\"nodes\":"<<count<<",\"suffix_bytes\":"<<size<<",\"original_bytes\":"<<total
           <<",\"group_size\":"<<stride<<",\"seconds\":"<<seconds<<"}\n";
}
