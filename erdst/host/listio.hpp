// -*- C++ -*-
// ERmod - Energy Representation Module
// Copyright (C) 2000- The ERmod authors
//
// This program is free software; you can redistribute it and/or
// modify it under the terms of the GNU General Public License
// as published by the Free Software Foundation; either version 2
// of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

// List-directed input as Fortran does it ("read(unit, *) a, b, ..."),
// as far as the input files of ERmod need it: items separated by
// blanks, tabs or commas; an empty item between two commas leaves its
// variable unchanged; "r*value" repeats a value; a slash ends the
// statement, leaving the remaining variables unchanged; character
// items may be delimited by quotes.
//
// One object stands for one read statement. Reading from a file, a
// statement starts on a new line and goes on to further lines until
// its list is satisfied; reading from one line of text ("internal
// file"), running out of items is the end-of-file condition.

#ifndef ERMOD_HOST_LISTIO_HPP
#define ERMOD_HOST_LISTIO_HPP

#include <cctype>
#include <charconv>
#include <istream>
#include <string>
#include <system_error>

namespace ermod {

class ListRead {
 public:
  // from one line of text
  explicit ListRead(std::string line) : line_(std::move(line)) {}
  // from a file: starts at the next line
  explicit ListRead(std::istream& in) : in_(&in) {
    if (!std::getline(*in_, line_)) failed_ = eof_ = true;
  }

  // false once an item was missing (end of file) or malformed
  bool ok() const { return !failed_; }
  // the failure was the end of the file
  bool at_end() const { return eof_; }

  ListRead& operator>>(int& x) {
    std::string t;
    if (next(t) && !parse_int(t, x)) failed_ = true;
    return *this;
  }
  ListRead& operator>>(float& x) { return real(x); }
  ListRead& operator>>(double& x) { return real(x); }
  // character(len = maxlen): longer items are cut
  ListRead& string(std::string& x, const std::size_t maxlen) {
    std::string t;
    if (next(t)) x = t.substr(0, maxlen);
    return *this;
  }

 private:
  template <class T>
  ListRead& real(T& x) {
    std::string t;
    if (next(t) && !parse_real(t, x)) failed_ = true;
    return *this;
  }

  static bool blank(const char c) { return c == ' ' || c == '\t' || c == '\r'; }

  // The next item. Returns false if the variable is to be left as it
  // is: an empty item, the statement ended by a slash, or a failure.
  bool next(std::string& item) {
    if (failed_ || slash_) return false;
    if (repeat_ > 0) {
      --repeat_;
      if (repeat_null_) return false;
      item = repeat_item_;
      return true;
    }
    // to the start of the item, taking further lines of a file as needed
    for (;;) {
      while (pos_ < line_.size() && blank(line_[pos_])) ++pos_;
      if (pos_ < line_.size()) break;
      if (!in_ || !std::getline(*in_, line_)) {
        failed_ = eof_ = true;  // end of file
        return false;
      }
      pos_ = 0;
    }
    if (line_[pos_] == '/') {
      slash_ = true;
      return false;
    }
    if (line_[pos_] == ',') {  // nothing between two separators
      ++pos_;
      return false;
    }

    bool null = false;
    std::string t;
    // repeat count
    {
      std::size_t j = pos_;
      while (j < line_.size() && std::isdigit(static_cast<unsigned char>(line_[j]))) ++j;
      if (j > pos_ && j < line_.size() && line_[j] == '*') {
        int r = 0;
        if (!parse_int(line_.substr(pos_, j - pos_), r) || r < 1) {
          failed_ = true;
          return false;
        }
        repeat_ = r - 1;
        pos_ = j + 1;
        if (pos_ >= line_.size() || blank(line_[pos_]) || line_[pos_] == ',' || line_[pos_] == '/') null = true;
      }
    }
    if (!null) {
      if (line_[pos_] == '\'' || line_[pos_] == '"') {
        const char quote = line_[pos_++];
        for (;;) {
          if (pos_ >= line_.size()) {
            failed_ = true;  // not closed on this line
            return false;
          }
          const char ch = line_[pos_++];
          if (ch == quote) {
            if (pos_ < line_.size() && line_[pos_] == quote) ++pos_;  // doubled: the character itself
            else break;
          }
          t.push_back(ch);
        }
      } else {
        while (pos_ < line_.size() && !blank(line_[pos_]) && line_[pos_] != ',' && line_[pos_] != '/')
          t.push_back(line_[pos_++]);
      }
    }
    // the separator after the item: blanks with at most one comma
    while (pos_ < line_.size() && blank(line_[pos_])) ++pos_;
    if (pos_ < line_.size() && line_[pos_] == ',') ++pos_;

    repeat_null_ = null;
    repeat_item_ = t;
    if (null) return false;
    item = t;
    return true;
  }

  static bool parse_int(const std::string& t, int& out) {
    const char* b = t.data();
    const char* e = b + t.size();
    if (b != e && *b == '+') ++b;
    if (b == e) return false;
    const auto r = std::from_chars(b, e, out, 10);
    return r.ec == std::errc() && r.ptr == e;
  }

  template <class T>
  static bool parse_real(const std::string& t, T& out) {
    // digits with an optional point, then an optional exponent whose
    // letter may be e, d or q
    std::string u;
    bool digits = false, exponent = false;
    for (std::size_t j = 0; j < t.size(); ++j) {
      const char c = t[j];
      if (std::isdigit(static_cast<unsigned char>(c))) {
        digits = true;
        u.push_back(c);
      } else if (c == '.' && !exponent) {
        u.push_back(c);
      } else if ((c == '+' || c == '-') && (j == 0 || u.back() == 'e')) {
        if (!(c == '+' && j == 0)) u.push_back(c);
      } else if (digits && !exponent && (c == 'e' || c == 'E' || c == 'd' || c == 'D' || c == 'q' || c == 'Q')) {
        exponent = true;
        u.push_back('e');
      } else {
        return false;
      }
    }
    if (!digits) return false;
    const auto r = std::from_chars(u.data(), u.data() + u.size(), out);
    return r.ec == std::errc() && r.ptr == u.data() + u.size();
  }

  std::istream* in_ = nullptr;
  std::string line_;
  std::size_t pos_ = 0;
  bool failed_ = false, slash_ = false, eof_ = false;
  int repeat_ = 0;
  bool repeat_null_ = false;
  std::string repeat_item_;
};

}  // namespace ermod

#endif  // ERMOD_HOST_LISTIO_HPP
