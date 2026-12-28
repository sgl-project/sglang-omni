#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cpu_asr {

inline std::u32string Utf8ToU32(const std::string &s) {
  std::u32string out;
  out.reserve(s.size());
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    uint8_t c = static_cast<uint8_t>(s[i]);
    if (c < 0x80) {
      out.push_back(c);
      i += 1;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
      char32_t cp = ((c & 0x1F) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3F);
      out.push_back(cp);
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
      char32_t cp = ((c & 0x0F) << 12) |
                    ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 6) |
                    (static_cast<uint8_t>(s[i + 2]) & 0x3F);
      out.push_back(cp);
      i += 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
      char32_t cp = ((c & 0x07) << 18) |
                    ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 12) |
                    ((static_cast<uint8_t>(s[i + 2]) & 0x3F) << 6) |
                    (static_cast<uint8_t>(s[i + 3]) & 0x3F);
      out.push_back(cp);
      i += 4;
    } else {
      i += 1;
    }
  }
  return out;
}

inline std::string U32ToUtf8(const std::u32string &s) {
  std::string out;
  out.reserve(s.size() * 2);
  for (char32_t cp : s) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  return out;
}

inline bool IsCjkOrPunct(char32_t cp) {
  if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF))
    return true;
  switch (cp) {
  case U'，':
  case U'。':
  case U'！':
  case U'？':
  case U'；':
  case U'：':
  case U'、':
  case U'（':
  case U'）':
  case U'《':
  case U'》':
  case U'「':
  case U'」':
    return true;
  default:
    return false;
  }
}

inline std::u32string CollapseRepeatLoopU32(const std::u32string &s) {
  // Collapse >=5 consecutive identical space-separated tokens (e.g. "V. V. V.
  // ...") to 1.
  std::vector<std::u32string> words;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && s[i] == U' ')
      ++i;
    if (i >= s.size())
      break;
    size_t j = i;
    while (j < s.size() && s[j] != U' ')
      ++j;
    words.push_back(s.substr(i, j - i));
    i = j;
  }
  if (words.size() < 5)
    return s;
  std::u32string out;
  for (size_t idx = 0; idx < words.size();) {
    size_t run = idx + 1;
    while (run < words.size() && words[run] == words[idx])
      ++run;
    // note (0xtoward): collapse dotted single-token decoding loops like V. V.
    // V. without dropping repeated words like no.
    size_t keep =
        (run - idx >= 5 && words[idx].size() <= 4 && words[idx].back() == U'.')
            ? 1
            : (run - idx);
    for (size_t k = 0; k < keep; ++k) {
      if (!out.empty())
        out.push_back(U' ');
      out += words[idx];
    }
    idx = run;
  }
  return out;
}

inline std::u32string NormalizeTokenForSeam(const std::u32string &w) {
  std::u32string res;
  for (char32_t c : w) {
    if (c >= U'A' && c <= U'Z')
      res.push_back(c + 32);
    else if ((c >= U'a' && c <= U'z') || (c >= U'0' && c <= U'9') ||
             (c >= 0x4E00 && c <= 0x9FFF)) {
      res.push_back(c);
    }
  }
  return res;
}

inline std::string SmartJoinChunks(const std::vector<std::string> &pieces,
                                   const std::vector<bool> &overlaps = {}) {
  std::u32string acc;
  for (size_t piece_idx = 0; piece_idx < pieces.size(); ++piece_idx) {
    const auto &raw = pieces[piece_idx];
    const bool dedupe_seam = piece_idx < overlaps.size() && overlaps[piece_idx];
    size_t l = 0, r = raw.size();
    while (l < r && std::isspace(static_cast<unsigned char>(raw[l])))
      ++l;
    while (r > l && std::isspace(static_cast<unsigned char>(raw[r - 1])))
      --r;
    if (l >= r)
      continue;
    std::u32string u = CollapseRepeatLoopU32(Utf8ToU32(raw.substr(l, r - l)));
    if (acc.empty()) {
      acc = std::move(u);
      continue;
    }

    // note (0xtoward): deduplicate a seam only when the two audio spans
    // actually overlapped.
    if (dedupe_seam) {
      // 1. Word-level overlap (English / space-separated): >=2 matching
      // normalized words (>=8 chars) or >=3 words
      struct Span {
        size_t start, end;
        std::u32string norm;
      };
      auto extract_words = [](const std::u32string &txt) {
        std::vector<Span> out;
        size_t i = 0;
        while (i < txt.size()) {
          while (i < txt.size() && txt[i] == U' ')
            ++i;
          if (i >= txt.size())
            break;
          size_t j = i;
          while (j < txt.size() && txt[j] != U' ')
            ++j;
          auto nm = NormalizeTokenForSeam(txt.substr(i, j - i));
          if (!nm.empty())
            out.push_back({i, j, std::move(nm)});
          i = j;
        }
        return out;
      };
      auto aw = extract_words(acc);
      auto uw = extract_words(u);
      size_t matched_word_len = 0;
      size_t max_k = std::min<size_t>({aw.size(), uw.size(), 18});
      for (size_t k = max_k; k >= 2; --k) {
        bool ok = true;
        size_t tot_chars = 0;
        for (size_t q = 0; q < k; ++q) {
          if (aw[aw.size() - k + q].norm != uw[q].norm) {
            ok = false;
            break;
          }
          tot_chars += uw[q].norm.size();
        }
        if (ok && (k >= 3 || tot_chars >= 8)) {
          matched_word_len = uw[k - 1].end;
          // If previous tail had sentence punctuation replaced at seam, trim
          // leading punct/space in remainder
          while (matched_word_len < u.size() &&
                 (u[matched_word_len] == U' ' || u[matched_word_len] == U',' ||
                  u[matched_word_len] == U'.' || u[matched_word_len] == U'，' ||
                  u[matched_word_len] == U'。')) {
            ++matched_word_len;
          }
          break;
        }
      }
      if (matched_word_len > 0) {
        u = u.substr(matched_word_len);
      } else {
        // 2. CJK-char overlap (>=3 CJK chars shared cleanly between end of acc
        // and start of u)
        auto is_cjk = [](char32_t c) {
          return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF);
        };
        std::vector<char32_t> ac, uc;
        std::vector<size_t> u_pos;
        for (char32_t c : acc)
          if (is_cjk(c))
            ac.push_back(c);
        for (size_t i = 0; i < u.size(); ++i)
          if (is_cjk(u[i])) {
            uc.push_back(u[i]);
            u_pos.push_back(i);
          }
        size_t ck_max = std::min<size_t>({ac.size(), uc.size(), 24});
        size_t cut_pos = 0;
        for (size_t k = ck_max; k >= 3; --k) {
          bool ok = true;
          for (size_t q = 0; q < k; ++q) {
            if (ac[ac.size() - k + q] != uc[q]) {
              ok = false;
              break;
            }
          }
          if (ok) {
            cut_pos = u_pos[k - 1] + 1;
            while (cut_pos < u.size() &&
                   (u[cut_pos] == U' ' || u[cut_pos] == U'，' ||
                    u[cut_pos] == U'。')) {
              ++cut_pos;
            }
            break;
          }
        }
        if (cut_pos > 0)
          u = u.substr(cut_pos);
      }
    }
    if (u.empty())
      continue;
    if (IsCjkOrPunct(acc.back()) && IsCjkOrPunct(u.front())) {
      acc += u;
    } else {
      acc.push_back(U' ');
      acc += u;
    }
  }
  return U32ToUtf8(acc);
}

inline int CnDigitVal(char32_t ch) {
  switch (ch) {
  case U'〇':
  case U'零':
    return 0;
  case U'一':
  case U'幺':
    return 1;
  case U'二':
  case U'两':
    return 2;
  case U'三':
    return 3;
  case U'四':
    return 4;
  case U'五':
    return 5;
  case U'六':
    return 6;
  case U'七':
    return 7;
  case U'八':
    return 8;
  case U'九':
    return 9;
  default:
    return -1;
  }
}

inline int CnDigitStrictVal(char32_t ch) {
  if (ch == U'两' || ch == U'幺')
    return -1;
  return CnDigitVal(ch);
}

inline int64_t CnUnitVal(char32_t ch) {
  switch (ch) {
  case U'十':
    return 10;
  case U'百':
    return 100;
  case U'千':
    return 1000;
  case U'万':
    return 10000;
  case U'亿':
    return 100000000;
  default:
    return -1;
  }
}

inline bool IsCnNumChar(char32_t ch) {
  return CnDigitVal(ch) >= 0 || CnUnitVal(ch) > 0;
}

inline std::optional<int64_t> ParseCnInt(const std::u32string &s) {
  if (s.empty())
    return std::nullopt;
  int64_t total = 0, sec = 0, num = 0;
  bool has_unit = false;
  for (char32_t ch : s) {
    int d = CnDigitVal(ch);
    if (d >= 0) {
      num = d;
      continue;
    }
    int64_t u = CnUnitVal(ch);
    if (u > 0) {
      has_unit = true;
      if (u >= 10000) {
        sec = (sec + num) * u;
        total += sec;
        sec = 0;
        num = 0;
      } else {
        if (num == 0 && ch == U'十')
          num = 1;
        sec += num * u;
        num = 0;
      }
      continue;
    }
    return std::nullopt;
  }
  if (!has_unit)
    return std::nullopt;
  return total + sec + num;
}

inline std::optional<int64_t> ParseCnIntOrSingle(const std::u32string &s) {
  for (char32_t ch : s) {
    if (CnUnitVal(ch) > 0)
      return ParseCnInt(s);
  }
  if (s.size() == 1) {
    int d = CnDigitVal(s[0]);
    if (d >= 0)
      return d;
  }
  return std::nullopt;
}

inline bool StartsWith(const std::u32string &s, size_t pos,
                       const std::u32string &pat) {
  return pos + pat.size() <= s.size() && s.compare(pos, pat.size(), pat) == 0;
}

inline std::string SmartPostprocess(const std::string &input) {
  std::u32string s = Utf8ToU32(input);
  // Trim outer ASCII whitespace
  size_t st = 0, en = s.size();
  while (st < en &&
         (s[st] == U' ' || s[st] == U'\t' || s[st] == U'\n' || s[st] == U'\r'))
    ++st;
  while (en > st && (s[en - 1] == U' ' || s[en - 1] == U'\t' ||
                     s[en - 1] == U'\n' || s[en - 1] == U'\r'))
    --en;
  s = s.substr(st, en - st);
  if (s.empty())
    return "";

  // 1. Strip spaces immediately after CJK punctuation
  {
    std::u32string t;
    t.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
      t.push_back(s[i]);
      switch (s[i]) {
      case U'，':
      case U'。':
      case U'！':
      case U'？':
      case U'；':
      case U'：':
      case U'、':
      case U'）':
      case U'】':
      case U'》':
      case U'」':
        while (i + 1 < s.size() && (s[i + 1] == U' ' || s[i + 1] == U'\t'))
          ++i;
        break;
      default:
        break;
      }
    }
    s = std::move(t);
  }

  // 1b. Merge spaced-out 3+ uppercase single-letter acronyms: e.g. "F B I" ->
  // "FBI"
  {
    auto is_upper = [](char32_t c) { return c >= U'A' && c <= U'Z'; };
    auto is_alpha = [](char32_t c) {
      return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z');
    };
    std::u32string t;
    t.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
      if (is_upper(s[i]) && (i == 0 || !is_alpha(s[i - 1]))) {
        size_t j = i;
        std::u32string letters;
        letters.push_back(s[j++]);
        while (j + 1 < s.size() && s[j] == U' ' && is_upper(s[j + 1])) {
          size_t k = j + 1;
          if (k + 1 < s.size() && is_alpha(s[k + 1]))
            break;
          letters.push_back(s[k]);
          j = k + 1;
        }
        if (letters.size() >= 3 && (j >= s.size() || !is_alpha(s[j]))) {
          t += letters;
          i = j;
          continue;
        }
      }
      t.push_back(s[i++]);
    }
    s = std::move(t);
  }

  // 2. Years before '年' or '财年': e.g. 一九九零年 -> 1990年, 二零零五财年 ->
  // 2005财年
  for (size_t i = 0; i + 4 < s.size(); ++i) {
    bool is_year = (s[i + 4] == U'年') ||
                   (i + 5 < s.size() && s[i + 4] == U'财' && s[i + 5] == U'年');
    if ((s[i] == U'一' || s[i] == U'二') && is_year) {
      int d1 = CnDigitStrictVal(s[i + 1]);
      int d2 = CnDigitStrictVal(s[i + 2]);
      int d3 = CnDigitStrictVal(s[i + 3]);
      if (d1 >= 0 && d2 >= 0 && d3 >= 0 && s[i + 1] != U'两' &&
          s[i + 2] != U'两' && s[i + 3] != U'两') {
        s[i] = static_cast<char32_t>(U'0' + (s[i] == U'一' ? 1 : 2));
        s[i + 1] = static_cast<char32_t>(U'0' + d1);
        s[i + 2] = static_cast<char32_t>(U'0' + d2);
        s[i + 3] = static_cast<char32_t>(U'0' + d3);
        i += 4;
      }
    }
  }

  // 3. Protect idiomatic phrases not glued to neighboring CN numerals
  static const std::vector<std::u32string> kProtected = {
      U"不计其数", U"七零八落", U"千篇一律", U"百战百胜", U"四面八方",
      U"十万火急", U"十分",     U"千万",     U"万一",     U"百万",
      U"百般",     U"百年",     U"千方",     U"千辛",     U"千秋",
      U"一生",     U"一贯",     U"一直",     U"一切",     U"一定",
      U"一起",     U"一齐",     U"一般",     U"一再",     U"一致",
      U"一带",     U"一旁",     U"一边",     U"一面",     U"一旦",
      U"一味",     U"一向",     U"一举",     U"一手",     U"一并",
      U"一时",     U"一流",     U"一概",     U"一律",     U"一如",
      U"一心",     U"一意",     U"一早",     U"一连",     U"一气",
      U"一经",     U"一触",     U"一朝",     U"一夕",     U"十字",
      U"抢七",     U"星期",     U"礼拜",     U"初一",     U"初二",
      U"初三",     U"大一",     U"大二",     U"大三",     U"大四",
      U"高一",     U"高二",     U"高三",
  };
  std::vector<std::u32string> saved_masks;
  for (const auto &w : kProtected) {
    size_t pos = 0;
    while ((pos = s.find(w, pos)) != std::u32string::npos) {
      bool left_num = (pos > 0 && IsCnNumChar(s[pos - 1]));
      bool right_num =
          (pos + w.size() < s.size() && IsCnNumChar(s[pos + w.size()]));
      if (!left_num && !right_num) {
        char32_t marker = static_cast<char32_t>(0xE100 + saved_masks.size());
        saved_masks.push_back(w);
        s.replace(pos, w.size(), 1, marker);
        pos += 1;
      } else {
        pos += w.size();
      }
    }
  }

  // Helper to replace subranges cleanly
  // 4. Percentages: 百分之<num>(点<digits>)?
  {
    std::u32string t;
    for (size_t i = 0; i < s.size();) {
      if (StartsWith(s, i, U"百分之")) {
        size_t j = i + 3;
        size_t a0 = j;
        while (j < s.size() && IsCnNumChar(s[j]))
          ++j;
        if (j > a0) {
          auto av = ParseCnIntOrSingle(s.substr(a0, j - a0));
          if (av.has_value()) {
            if (j < s.size() && s[j] == U'点') {
              size_t b0 = j + 1, k = b0;
              while (k < s.size() && CnDigitStrictVal(s[k]) >= 0)
                ++k;
              if (k > b0) {
                t += Utf8ToU32(std::to_string(*av)) + U".";
                for (size_t q = b0; q < k; ++q) {
                  t.push_back(
                      static_cast<char32_t>(U'0' + CnDigitStrictVal(s[q])));
                }
                t.push_back(U'%');
                i = k;
                continue;
              }
            } else {
              t += Utf8ToU32(std::to_string(*av)) + U"%";
              i = j;
              continue;
            }
          }
        }
      }
      t.push_back(s[i++]);
    }
    s = std::move(t);
  }

  // 5. Decimals followed by unit markers:
  // <num>点<digits>(?=[%％倍米毫厘公分千公里吨克秒天年万亿个只条])
  {
    static const std::u32string kDecUnits =
        U"%％倍米毫厘公分千公里吨克秒天年万亿个只条级度";
    std::u32string t;
    for (size_t i = 0; i < s.size();) {
      if (IsCnNumChar(s[i])) {
        size_t j = i;
        while (j < s.size() && IsCnNumChar(s[j]))
          ++j;
        if (j + 1 < s.size() && s[j] == U'点') {
          size_t k = j + 1;
          while (k < s.size() && CnDigitStrictVal(s[k]) >= 0)
            ++k;
          if (k > j + 1 && k < s.size() &&
              kDecUnits.find(s[k]) != std::u32string::npos) {
            auto av = ParseCnIntOrSingle(s.substr(i, j - i));
            if (av.has_value()) {
              t += Utf8ToU32(std::to_string(*av)) + U".";
              for (size_t q = j + 1; q < k; ++q) {
                t.push_back(
                    static_cast<char32_t>(U'0' + CnDigitStrictVal(s[q])));
              }
              i = k;
              continue;
            }
          }
        }
      }
      t.push_back(s[i++]);
    }
    s = std::move(t);
  }

  // 6. Times: ([零一..十]{1,3})点(半|一刻|三刻|零<d>|<minute>) before time
  // delimiter/EOF
  {
    auto is_time_end = [&](size_t idx) {
      if (idx >= s.size())
        return true;
      static const std::u32string kEnd = U"至到—和与，。、之间前后的 \t";
      return s[idx] == U'-' || kEnd.find(s[idx]) != std::u32string::npos;
    };
    std::u32string t;
    for (size_t i = 0; i < s.size();) {
      if (IsCnNumChar(s[i])) {
        size_t j = i;
        while (j < s.size() && (CnDigitVal(s[j]) >= 0 || s[j] == U'十') &&
               j - i < 3)
          ++j;
        if (j > i && j + 1 < s.size() && s[j] == U'点') {
          auto hv = ParseCnIntOrSingle(s.substr(i, j - i));
          if (hv.has_value() && *hv >= 0 && *hv <= 23) {
            int mv = -1;
            size_t next_pos = j + 1;
            if (s[next_pos] == U'半') {
              mv = 30;
              next_pos += 1;
            } else if (StartsWith(s, next_pos, U"一刻")) {
              mv = 15;
              next_pos += 2;
            } else if (StartsWith(s, next_pos, U"三刻")) {
              mv = 45;
              next_pos += 2;
            } else if (s[next_pos] == U'零' && next_pos + 1 < s.size() &&
                       CnDigitVal(s[next_pos + 1]) >= 0) {
              mv = CnDigitVal(s[next_pos + 1]);
              next_pos += 2;
            } else {
              size_t m0 = next_pos, m1 = m0;
              while (m1 < s.size() &&
                     (CnDigitVal(s[m1]) >= 0 || s[m1] == U'十') && m1 - m0 < 3)
                ++m1;
              if (m1 > m0 &&
                  s.substr(m0, m1 - m0).find(U'十') != std::u32string::npos) {
                auto mv_opt = ParseCnInt(s.substr(m0, m1 - m0));
                if (mv_opt.has_value() && *mv_opt >= 0 && *mv_opt <= 59) {
                  mv = static_cast<int>(*mv_opt);
                  next_pos = m1;
                }
              }
            }
            if (mv >= 0 && is_time_end(next_pos)) {
              char buf[16];
              std::snprintf(buf, sizeof(buf), "%02d:%02d",
                            static_cast<int>(*hv), mv);
              t += Utf8ToU32(buf);
              i = next_pos;
              continue;
            }
          }
        }
      }
      t.push_back(s[i++]);
    }
    s = std::move(t);
  }

  // 7. Route / bus digits before [路号线楼室] (2..6 bare digits)
  {
    static const std::u32string kRouteSuffix = U"路号线楼室";
    std::u32string t;
    for (size_t i = 0; i < s.size();) {
      if (CnDigitStrictVal(s[i]) >= 0) {
        size_t j = i;
        while (j < s.size() && CnDigitStrictVal(s[j]) >= 0 && j - i < 6)
          ++j;
        if (j - i >= 2 && j < s.size() &&
            kRouteSuffix.find(s[j]) != std::u32string::npos) {
          for (size_t k = i; k < j; ++k) {
            t.push_back(static_cast<char32_t>(U'0' + CnDigitStrictVal(s[k])));
          }
          i = j;
          continue;
        }
      }
      t.push_back(s[i++]);
    }
    s = std::move(t);
  }

  // 8. Composite multi-digit CN numbers containing 十/百/千/万/亿
  {
    std::u32string t;
    for (size_t i = 0; i < s.size();) {
      if (IsCnNumChar(s[i])) {
        size_t j = i;
        bool has_unit = false;
        while (j < s.size() && IsCnNumChar(s[j])) {
          if (CnUnitVal(s[j]) > 0)
            has_unit = true;
          ++j;
        }
        std::u32string chunk = s.substr(i, j - i);
        if (has_unit) {
          if (chunk.size() >= 2 &&
              (chunk.back() == U'万' || chunk.back() == U'亿')) {
            auto pv = ParseCnIntOrSingle(chunk.substr(0, chunk.size() - 1));
            if (pv.has_value()) {
              t += Utf8ToU32(std::to_string(*pv));
              t.push_back(chunk.back());
              i = j;
              continue;
            }
          }
          auto val = ParseCnInt(chunk);
          if (val.has_value()) {
            t += Utf8ToU32(std::to_string(*val));
            i = j;
            continue;
          }
        }
        t += chunk;
        i = j;
      } else {
        t.push_back(s[i++]);
      }
    }
    s = std::move(t);
  }

  // 9. Clear single-digit months after \d年 or before [日号底初\d] and single
  // digits before physical units
  {
    static const std::vector<std::u32string> kUnits = {
        U"平方公里", U"摄氏度", U"华氏度", U"英寸", U"英里", U"英尺",
        U"公里",     U"厘米",   U"毫米",   U"微米", U"纳米", U"公斤",
        U"千克",     U"毫克",   U"兆瓦",   U"千瓦", U"小时", U"分钟",
        U"秒钟",     U"年代",   U"世纪",   U"万",
    };
    std::u32string t;
    for (size_t i = 0; i < s.size(); ++i) {
      int d = CnDigitVal(s[i]);
      bool converted = false;
      if (d >= 1 && d <= 9) {
        // Month checks
        if (i + 1 < s.size() && s[i + 1] == U'月' && s[i] != U'两') {
          bool after_year =
              (!t.empty() && t.back() == U'年' && t.size() >= 2 &&
               t[t.size() - 2] >= U'0' && t[t.size() - 2] <= U'9');
          bool before_date =
              (i + 2 < s.size() &&
               (s[i + 2] == U'日' || s[i + 2] == U'号' || s[i + 2] == U'底' ||
                s[i + 2] == U'初' || (s[i + 2] >= U'0' && s[i + 2] <= U'9')));
          if (after_year || before_date) {
            t.push_back(static_cast<char32_t>(U'0' + d));
            converted = true;
          }
        }
        // Unit checks
        if (!converted) {
          for (const auto &u : kUnits) {
            if (StartsWith(s, i + 1, u)) {
              t.push_back(static_cast<char32_t>(U'0' + d));
              converted = true;
              break;
            }
          }
        }
      }
      if (!converted)
        t.push_back(s[i]);
    }
    s = std::move(t);
  }

  // 10. Ratio e.g. 六比六 -> 6-6
  {
    std::u32string t;
    for (size_t i = 0; i < s.size();) {
      if (i + 2 < s.size() && s[i + 1] == U'比') {
        int a = CnDigitStrictVal(s[i]);
        int b = CnDigitStrictVal(s[i + 2]);
        if (a >= 0 && b >= 0) {
          t.push_back(static_cast<char32_t>(U'0' + a));
          t.push_back(U'-');
          t.push_back(static_cast<char32_t>(U'0' + b));
          i += 3;
          continue;
        }
      }
      t.push_back(s[i++]);
    }
    s = std::move(t);
  }

  // 11. Restore masked words
  {
    std::u32string t;
    t.reserve(s.size());
    for (char32_t ch : s) {
      if (ch >= 0xE100 &&
          static_cast<size_t>(ch - 0xE100) < saved_masks.size()) {
        t += saved_masks[ch - 0xE100];
      } else {
        t.push_back(ch);
      }
    }
    s = std::move(t);
  }

  return U32ToUtf8(s);
}

} // namespace cpu_asr
