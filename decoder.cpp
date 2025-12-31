#include "fft.h"

#include <cmath>
#include "decoder.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include "huffman.h"

struct Channel {
    uint8_t horizontal;
    uint8_t vertical;
    uint8_t id_table;
    uint8_t id_dc;
    uint8_t id_ac;
};

struct Information {
    bool begin = false;
    bool end = false;
    bool sos = false;
    bool sof = false;
    std::string comment;
    std::unordered_map<uint8_t, std::vector<std::vector<uint16_t>>> tables;
    uint8_t precision;
    uint16_t height;
    uint16_t width;
    std::unordered_map<uint8_t, Channel> channels;
    std::unordered_map<uint8_t, HuffmanTree> huffmans;
    std::vector<std::vector<RGB>> picture;

    void Begin() {
        if (begin) {
            throw std::runtime_error("");
        }
        begin = true;
    }
    void End() {
        end = true;
    }
};

class BitReader {
public:
    BitReader(std::istream& input) : input_(input) {
    }

    std::optional<uint16_t> ReadBits(size_t count, bool must = true) {
        while (bits_ < count) {
            char c;
            if (!input_.get(c)) {
                if (must) {
                    throw std::runtime_error("");
                }
                return std::nullopt;
            }
            uint8_t byte = c;

            if (byte == 0xFF) {
                last_ff_ = true;
            } else if (byte == 0x00 && last_ff_ && sos_) {
                last_ff_ = false;
                continue;
            } else {
                last_ff_ = false;
            }
            buf_ <<= 8;
            buf_ += byte;
            bits_ += 8;
        }

        uint16_t result = (buf_ >> (bits_ - count));
        buf_ ^= ((buf_ >> (bits_ - count)) << (bits_ - count));
        bits_ -= count;

        return result;
    }

    void Sos(bool sos) {
        sos_ = sos;
    }

    void Reset() {
        bits_ = 0;
        buf_ = 0;
        last_ff_ = false;
        sos_ = false;
    }

private:
    std::istream& input_;
    uint32_t buf_ = 0;
    size_t bits_ = 0;

    bool last_ff_ = false;
    bool sos_ = false;
};

bool IsBegin(uint8_t marker) {
    return marker == 0xD8;
}
bool IsEnd(uint8_t marker) {
    return marker == 0xD9;
}
bool IsCom(uint8_t marker) {
    return marker == 0xFE;
}
bool IsAPPn(uint8_t marker) {
    return 0xE0 <= marker && marker <= 0xEF;
}
bool IsDQT(uint8_t marker) {
    return marker == 0xDB;
}
bool IsSOF(uint8_t marker) {
    return marker == 0xC0;
}
bool IsDHT(uint8_t marker) {
    return marker == 0xC4;
}
bool IsSOS(uint8_t marker) {
    return marker == 0xDA;
}

void GetComment(uint16_t len, BitReader& reader, Information& info) {
    std::string com;
    while (len-- > 0) {
        uint8_t c = reader.ReadBits(8).value();
        com += static_cast<char>(c);
    }
    info.comment = com;
}

void Skip(uint16_t len, BitReader& reader) {
    while (len-- > 0) {
        reader.ReadBits(8);
    }
}

void DQT(uint16_t len, BitReader& reader, Information& info) {
    while (len > 0) {
        if (len < 1) {
            throw std::runtime_error("");
        }

        uint8_t len_values = reader.ReadBits(4).value() + 1;
        uint8_t id_table = reader.ReadBits(4).value();

        if (len < 1 + 64 * len_values) {
            throw std::runtime_error("");
        }

        len -= 1 + 64 * len_values;
        std::vector<std::vector<uint16_t>> cur_table(8, std::vector<uint16_t>(8));
        std::vector<uint16_t> cur_vec(64);
        for (size_t i = 0; i < 64; ++i) {
            cur_vec[i] = reader.ReadBits(8 * len_values).value();
        }

        size_t cur_ind = 0;
        for (int s = 0; s < 8 * 8; ++s) {
            if (s % 2 == 0) {
                for (int i = 7; i >= 0; --i) {
                    int j = s - i;
                    if (0 <= j && j < 8) {
                        cur_table[i][j] = cur_vec[cur_ind++];
                    }
                }
            } else {
                for (int i = 0; i < 8; ++i) {
                    int j = s - i;
                    if (0 <= j && j < 8) {
                        cur_table[i][j] = cur_vec[cur_ind++];
                    }
                }
            }
        }

        info.tables[id_table] = cur_table;
    }
}

void SOF(uint16_t len, BitReader& reader, Information& info) {
    if (len < 6 || info.sof) {
        throw std::runtime_error("");
    }
    info.sof = true;

    info.precision = reader.ReadBits(8).value();
    info.height = reader.ReadBits(16).value();
    info.width = reader.ReadBits(16).value();
    if (info.height == 0 || info.width == 0) {
        throw std::runtime_error("");
    }

    uint8_t count_channels = reader.ReadBits(8).value();

    if (count_channels != 1 && count_channels != 3) {
        throw std::runtime_error("");
    }

    if (len != 6 + count_channels * 3) {
        throw std::runtime_error("");
    }

    for (uint8_t i = 0; i < count_channels; ++i) {
        uint8_t id_channel = reader.ReadBits(8).value();
        uint8_t horizontal = reader.ReadBits(4).value();
        uint8_t vertical = reader.ReadBits(4).value();
        uint8_t id_table = reader.ReadBits(8).value();

        info.channels[id_channel].horizontal = horizontal;
        info.channels[id_channel].vertical = vertical;
        info.channels[id_channel].id_table = id_table;
    }
}

void DHT(uint16_t len, BitReader& reader, Information& info) {
    while (len > 0) {
        uint8_t type = reader.ReadBits(4).value();
        uint8_t id_table = reader.ReadBits(4).value();
        std::vector<uint8_t> code_lengths(16);
        int sum_len = 0;
        for (int i = 0; i < 16; ++i) {
            code_lengths[i] = reader.ReadBits(8).value();
            sum_len += code_lengths[i];
        }

        if (len < 17 + sum_len) {
            throw std::runtime_error("");
        }
        len -= 17 + sum_len;
        std::vector<uint8_t> values(sum_len);
        for (int i = 0; i < sum_len; ++i) {
            values[i] = reader.ReadBits(8).value();
        }

        info.huffmans[(type << 4) | id_table].Build(code_lengths, values);
    }
}

void TrueCoef(int& val, int count_bit) {
    if (count_bit == 0) {
        val = 0;
        return;
    }

    if (!(val & (1 << (count_bit - 1)))) {
        val -= (1 << count_bit) - 1;
    }
}

void ReadTable(BitReader& reader, Information& info, std::vector<std::vector<int>>& table,
               uint8_t id_channel) {
    std::vector<int> values;
    if (!info.channels.count(id_channel)) {
        throw std::runtime_error("");
    }
    uint8_t id_haffman_dc = info.channels[id_channel].id_dc;
    uint8_t id_haffman_ac = info.channels[id_channel].id_ac;

    if (!info.huffmans.contains((0 << 4) | id_haffman_dc)) {
        throw std::runtime_error("");
    }

    auto& dc_tree = info.huffmans[(0 << 4) | id_haffman_dc];
    int count_bit;

    int mx = 16;
    while (!dc_tree.Move(reader.ReadBits(1).value(), count_bit)) {
        --mx;
        if (mx == 0) {
            throw std::runtime_error("");
        }
    }

    int dc_coef = 0;
    for (int bit = 0; bit < count_bit; ++bit) {
        dc_coef = (dc_coef << 1) | reader.ReadBits(1).value();
    }
    TrueCoef(dc_coef, count_bit);
    values.push_back(dc_coef);

    if (!info.huffmans.contains((1 << 4) | id_haffman_ac)) {
        throw std::runtime_error("");
    }

    auto& ac_tree = info.huffmans[(1 << 4) | id_haffman_ac];
    while (values.size() < 64) {
        int data;

        int mx = 16;
        while (!ac_tree.Move(reader.ReadBits(1).value(), data)) {
            --mx;
            if (mx == 0) {
                throw std::runtime_error("");
            }
        }

        int count_zero = (data >> 4);
        count_bit = data & 0xF;

        if (count_zero + count_bit == 0) {
            while (values.size() < 64) {
                values.push_back(0);
            }
            break;
        }

        if (values.size() + count_zero > 64) {
            throw std::runtime_error("");
        }

        while (count_zero--) {
            values.push_back(0);
        }

        int ac_coef = 0;
        for (int bit = 0; bit < count_bit; ++bit) {
            ac_coef = (ac_coef << 1) | reader.ReadBits(1).value();
        }
        TrueCoef(ac_coef, count_bit);

        if (values.size() + 1 > 64) {
            throw std::runtime_error("");
        }
        values.push_back(ac_coef);
    }

    size_t cur_ind = 0;
    for (int s = 0; s < 8 * 8; ++s) {
        if (s % 2 == 0) {
            for (int i = 7; i >= 0; --i) {
                int j = s - i;
                if (0 <= j && j < 8) {
                    table[i][j] = values[cur_ind++];
                }
            }
        } else {
            for (int i = 0; i < 8; ++i) {
                int j = s - i;
                if (0 <= j && j < 8) {
                    table[i][j] = values[cur_ind++];
                }
            }
        }
    }
}

void Quantization(Information& info, std::vector<std::vector<int>>& table, uint8_t id_channel) {
    if (!info.channels.contains(id_channel)) {
        throw std::runtime_error("");
    }

    if (!info.channels.contains(id_channel)) {
        throw std::runtime_error("");
    }

    auto id_table = info.channels[id_channel].id_table;

    if (!info.tables.contains(id_table)) {
        throw std::runtime_error("");
    }

    if (!info.tables.contains(id_table)) {
        throw std::runtime_error("");
    }

    auto& quant = info.tables[id_table];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            table[i][j] *= quant[i][j];
        }
    }
}

void SOS(uint16_t len, BitReader& reader, Information& info) {
    reader.Sos(true);

    if (len < 1 || info.sos || !info.sof) {
        throw std::runtime_error("");
    }
    info.sos = true;
    --len;

    uint8_t count_channels = reader.ReadBits(8).value();
    if (count_channels != 1 && count_channels != 3) {
        throw std::runtime_error("");
    }

    if (len < count_channels * 2) {
        throw std::runtime_error("");
    }
    len -= count_channels * 2;

    for (uint8_t i = 0; i < count_channels; ++i) {
        uint8_t id_channel = reader.ReadBits(8).value();
        uint8_t id_dc = reader.ReadBits(4).value();
        uint8_t id_ac = reader.ReadBits(4).value();

        info.channels[id_channel].id_dc = id_dc;
        info.channels[id_channel].id_ac = id_ac;
    }

    if (len < 3) {
        throw std::runtime_error("");
    }
    len -= 3;

    uint8_t s1 = reader.ReadBits(8).value();
    uint8_t s2 = reader.ReadBits(8).value();
    uint8_t s3 = reader.ReadBits(8).value();

    if (s1 != 0x00 || s2 != 0x3F || s3 != 0x00) {
        throw std::runtime_error("");
    }

    int count_y = info.channels[1].horizontal * info.channels[1].vertical;
    int count_cb = info.channels[2].horizontal * info.channels[2].vertical;
    int count_cr = info.channels[3].horizontal * info.channels[3].vertical;

    std::vector<std::vector<int>> y_values(info.height, std::vector<int>(info.width));
    std::vector<std::vector<int>> cb_values(info.height, std::vector<int>(info.width, 128));
    std::vector<std::vector<int>> cr_values(info.height, std::vector<int>(info.width, 128));

    int mx_h = 8 * std::max(info.channels[1].horizontal,
                            std::max(info.channels[2].horizontal, info.channels[3].horizontal));
    int mx_v = 8 * std::max(info.channels[1].vertical,
                            std::max(info.channels[2].vertical, info.channels[3].vertical));

    if (mx_h == 0 || mx_v == 0) {
        throw std::runtime_error("");
    }
    int count_mcu_hor = (info.width + mx_h - 1) / mx_h;
    int count_mcu_ver = (info.height + mx_v - 1) / mx_v;

    std::vector<double> idct_in(64), idct_out(64);
    DctCalculator idct(8, &idct_in, &idct_out);

    auto make_idct = [&](std::vector<std::vector<int>>& values) {
        for (int i = 0; i < 64; ++i) {
            idct_in[i] = values[i / 8][i % 8];
        }

        idct.Inverse();

        for (int i = 0; i < 64; ++i) {
            values[i / 8][i % 8] = std::min(std::max(0.0, idct_out[i] + 128.0), 255.0);
        }
    };

    int last_dc_y = 0;
    int last_dc_cb = 0;
    int last_dc_cr = 0;

    for (int i_mcu = 0; i_mcu < count_mcu_ver; ++i_mcu) {
        for (int j_mcu = 0; j_mcu < count_mcu_hor; ++j_mcu) {
            std::vector<std::vector<std::vector<int>>> y_table(
                count_y, std::vector<std::vector<int>>(8, std::vector<int>(8)));
            std::vector<std::vector<std::vector<int>>> cb_table(
                count_cb, std::vector<std::vector<int>>(8, std::vector<int>(8)));
            std::vector<std::vector<std::vector<int>>> cr_table(
                count_cr, std::vector<std::vector<int>>(8, std::vector<int>(8)));

            for (int i = 0; i < count_y; ++i) {
                ReadTable(reader, info, y_table[i], 1);
                y_table[i][0][0] += last_dc_y;
                last_dc_y = y_table[i][0][0];

                Quantization(info, y_table[i], 1);
                make_idct(y_table[i]);
            }
            for (int i = 0; i < count_cb; ++i) {
                ReadTable(reader, info, cb_table[i], 2);
                cb_table[i][0][0] += last_dc_cb;
                last_dc_cb = cb_table[i][0][0];

                Quantization(info, cb_table[i], 2);
                make_idct(cb_table[i]);
            }
            for (int i = 0; i < count_cr; ++i) {
                ReadTable(reader, info, cr_table[i], 3);
                cr_table[i][0][0] += last_dc_cr;
                last_dc_cr = cr_table[i][0][0];

                Quantization(info, cr_table[i], 3);
                make_idct(cr_table[i]);
            }

            for (int i = 0; i < mx_v; ++i) {
                int x = i_mcu * mx_v + i;
                if (x >= info.height) {
                    break;
                }
                for (int j = 0; j < mx_h; ++j) {
                    int y = j_mcu * mx_h + j;
                    if (y >= info.width) {
                        break;
                    }

                    int xx = i / (mx_v / 8 / info.channels[1].vertical);
                    int yy = j / (mx_h / 8 / info.channels[1].horizontal);
                    y_values[x][y] =
                        y_table[xx / 8 * info.channels[1].horizontal + yy / 8][xx % 8][yy % 8];

                    if (count_channels == 3) {
                        xx = i / (mx_v / 8 / info.channels[2].vertical);
                        yy = j / (mx_h / 8 / info.channels[2].horizontal);
                        cb_values[x][y] =
                            cb_table[xx / 8 * info.channels[2].horizontal + yy / 8][xx % 8][yy % 8];

                        xx = i / (mx_v / 8 / info.channels[3].vertical);
                        yy = j / (mx_h / 8 / info.channels[3].horizontal);
                        cr_values[x][y] =
                            cr_table[xx / 8 * info.channels[3].horizontal + yy / 8][xx % 8][yy % 8];
                    }
                }
            }
        }
    }

    info.picture.resize(info.height, std::vector<RGB>(info.width));

    for (int i = 0; i < info.height; ++i) {
        for (int j = 0; j < info.width; ++j) {
            info.picture[i][j].r = std::round(static_cast<double>(y_values[i][j]) +
                                              1.402 * (static_cast<double>(cr_values[i][j]) - 128));
            info.picture[i][j].g =
                std::round(static_cast<double>(y_values[i][j]) -
                           0.34414 * (static_cast<double>(cb_values[i][j]) - 128) -
                           0.71414 * (static_cast<double>(cr_values[i][j]) - 128));
            info.picture[i][j].b = std::round(static_cast<double>(y_values[i][j]) +
                                              1.772 * (static_cast<double>(cb_values[i][j]) - 128));

            info.picture[i][j].r = std::min(std::max(info.picture[i][j].r, 0), 255);
            info.picture[i][j].g = std::min(std::max(info.picture[i][j].g, 0), 255);
            info.picture[i][j].b = std::min(std::max(info.picture[i][j].b, 0), 255);
        }
    }

    reader.Reset();
}

void DoMarker(BitReader& reader, Information& info) {
    uint8_t marker = reader.ReadBits(8).value();
    if (marker == 0xFF) {
        DoMarker(reader, info);
        return;
    }

    if (IsBegin(marker)) {
        info.Begin();
        return;
    }

    if (IsEnd(marker)) {
        info.End();
        return;
    }

    if (!info.begin) {
        return;
    }

    uint16_t len = reader.ReadBits(16).value();
    if (len < 2) {
        throw std::runtime_error("");
    }

    if (IsCom(marker)) {
        GetComment(len - 2, reader, info);
    } else if (IsAPPn(marker)) {
        Skip(len - 2, reader);
    } else if (IsDQT(marker)) {
        DQT(len - 2, reader, info);
    } else if (IsSOF(marker)) {
        SOF(len - 2, reader, info);
    } else if (IsDHT(marker)) {
        DHT(len - 2, reader, info);
    } else if (IsSOS(marker)) {
        SOS(len - 2, reader, info);
    } else if (info.begin) {
        throw std::runtime_error("");
    }
}

Image Decode(std::istream& input) {
    Information info;
    BitReader reader(input);

    while (auto ff = reader.ReadBits(8, false)) {
        if (info.begin && ff != 0xFF) {
            throw std::runtime_error("");
        }

        if (ff != 0xFF) {
            continue;
        }

        DoMarker(reader, info);
        if (info.end) {
            break;
        }
    }

    if (!info.begin || !info.end) {
        throw std::runtime_error("");
    }

    Image pic;
    pic.SetComment(info.comment);
    pic.SetSize(info.width, info.height);
    for (int i = 0; i < info.height; ++i) {
        for (int j = 0; j < info.width; ++j) {
            pic.SetPixel(i, j, info.picture[i][j]);
        }
    }

    return pic;
}