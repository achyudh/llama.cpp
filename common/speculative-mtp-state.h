#pragma once

#include "llama.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

struct common_mtp_state {
    struct row {
        llama_token id;
        llama_pos pos;
    };

    std::vector<float> pending;
    std::vector<row> rows;
    std::vector<float> hidden;
    int32_t keep = -1;
    bool next = false;
    bool current = false;
};

inline std::vector<uint8_t> common_mtp_state_save(const common_mtp_state & state) {
    const size_t width = state.pending.size();
    const size_t rows = state.rows.size();
    if (!width || width > UINT32_MAX || rows > 64 || width > (SIZE_MAX - 24 - rows*sizeof(common_mtp_state::row))/(sizeof(float)*(rows + 1)) ||
        state.hidden.size() != width*rows || state.keep < -1 || state.keep > (int32_t) rows) {
        throw std::invalid_argument("invalid MTP state");
    }

    const uint32_t header[] = {0x3150544d, 1, (uint32_t) width, (uint32_t) rows, (uint32_t) state.keep, uint32_t(state.next) | (uint32_t(state.current) << 1)};
    std::vector<uint8_t> data(sizeof(header) + width*(rows + 1)*sizeof(float) + rows*sizeof(common_mtp_state::row));
    size_t offset = 0;
    auto write = [&](const void * src, size_t bytes) {
        if (bytes) {
            std::memcpy(data.data() + offset, src, bytes);
        }
        offset += bytes;
    };
    write(header, sizeof(header));
    write(state.pending.data(), width*sizeof(float));
    write(state.rows.data(), rows*sizeof(common_mtp_state::row));
    write(state.hidden.data(), state.hidden.size()*sizeof(float));
    return data;
}

inline common_mtp_state common_mtp_state_load(const std::vector<uint8_t> & data, uint32_t width, uint32_t vocab) {
    uint32_t header[6];
    if (data.size() < sizeof(header)) {
        throw std::invalid_argument("missing MTP state");
    }
    std::memcpy(header, data.data(), sizeof(header));
    int32_t keep;
    std::memcpy(&keep, &header[4], sizeof(keep));
    if (header[0] != 0x3150544d || header[1] != 1 || header[2] != width || !width || header[3] > 64 || header[5] > 3 || keep < -1 || keep > (int32_t) header[3]) {
        throw std::invalid_argument("incompatible MTP state");
    }
    const size_t rows = header[3];
    const size_t row_bytes = rows*sizeof(common_mtp_state::row);
    if (width > (SIZE_MAX - sizeof(header) - row_bytes)/(sizeof(float)*(rows + 1)) || data.size() != sizeof(header) + row_bytes + size_t(width)*(rows + 1)*sizeof(float)) {
        throw std::invalid_argument("invalid MTP state size");
    }

    common_mtp_state state;
    state.pending.resize(width);
    state.rows.resize(rows);
    state.hidden.resize(size_t(width)*rows);
    state.keep = keep;
    state.next = header[5] & 1;
    state.current = header[5] & 2;
    size_t offset = sizeof(header);
    auto read = [&](void * dst, size_t bytes) {
        if (bytes) {
            std::memcpy(dst, data.data() + offset, bytes);
        }
        offset += bytes;
    };
    read(state.pending.data(), state.pending.size()*sizeof(float));
    read(state.rows.data(), row_bytes);
    read(state.hidden.data(), state.hidden.size()*sizeof(float));
    for (const auto & row : state.rows) {
        if (row.id < 0 || (uint32_t) row.id >= vocab || row.pos < 0) {
            throw std::invalid_argument("invalid MTP state row");
        }
    }
    return state;
}
