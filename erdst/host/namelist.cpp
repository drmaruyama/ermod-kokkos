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

#include "namelist.hpp"

#include <cctype>
#include <charconv>
#include <cstring>
#include <system_error>
#include <utility>

namespace ermod {

namespace {

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool is_name_start(const char c) { return std::isalpha(static_cast<unsigned char>(c)) || c == '_'; }
bool is_name_char(const char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }
bool is_blank(const char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

// Position in the text, with what the grammar needs.
class Cursor {
 public:
  explicit Cursor(const std::string& text) : s_(text) {}

  bool at_end() const { return i_ >= s_.size(); }
  char peek() const { return at_end() ? '\0' : s_[i_]; }
  std::size_t pos() const { return i_; }
  void set_pos(const std::size_t i) { i_ = i; }
  void advance() { ++i_; }

  // blanks, line ends and comments
  void skip_blank() {
    while (!at_end()) {
      if (is_blank(s_[i_])) {
        ++i_;
      } else if (s_[i_] == '!') {
        while (!at_end() && s_[i_] != '\n') ++i_;
      } else {
        break;
      }
    }
  }

  std::string name() {
    std::string out;
    while (!at_end() && is_name_char(s_[i_])) out.push_back(s_[i_++]);
    return lower(out);
  }

  // true if a name follows here that is being assigned to ("name =" or
  // "name(...) ="): the start of the next assignment, not a value
  bool at_assignment() const {
    std::size_t j = i_;
    if (j >= s_.size() || !is_name_start(s_[j])) return false;
    while (j < s_.size() && is_name_char(s_[j])) ++j;
    while (j < s_.size() && (s_[j] == ' ' || s_[j] == '\t')) ++j;
    if (j < s_.size() && s_[j] == '(') {
      while (j < s_.size() && s_[j] != ')' && s_[j] != '\n') ++j;
      if (j < s_.size() && s_[j] == ')') ++j;
      while (j < s_.size() && (s_[j] == ' ' || s_[j] == '\t')) ++j;
    }
    return j < s_.size() && s_[j] == '=';
  }

  int line() const {
    int n = 1;
    for (std::size_t j = 0; j < i_ && j < s_.size(); ++j)
      if (s_[j] == '\n') ++n;
    return n;
  }

  [[noreturn]] void fail(const std::string& what) const {
    throw NamelistError("line " + std::to_string(line()) + ": " + what);
  }

 private:
  const std::string& s_;
  std::size_t i_ = 0;
};

// One item of a value list.
struct Item {
  bool null = true;     // nothing between the separators
  bool quoted = false;  // a delimited character string
  std::string text;
};

bool parse_int(const std::string& t, int& out) {
  const char* b = t.data();
  const char* e = b + t.size();
  if (b != e && *b == '+') ++b;
  if (b == e) return false;
  const auto r = std::from_chars(b, e, out, 10);
  return r.ec == std::errc() && r.ptr == e;
}

template <class T>
bool parse_real(const std::string& t, T& out) {
  // Fortran allows d as the exponent letter
  std::string u = t;
  for (char& c : u)
    if (c == 'd' || c == 'D') c = 'e';
  const char* b = u.data();
  const char* e = b + u.size();
  if (b != e && *b == '+') ++b;
  if (b == e) return false;
  // not what from_chars would take for a number
  if (std::isalpha(static_cast<unsigned char>(*b))) return false;
  if (*b == '-' && b + 1 != e && std::isalpha(static_cast<unsigned char>(b[1]))) return false;
  const auto r = std::from_chars(b, e, out);
  return r.ec == std::errc() && r.ptr == e;
}

bool parse_logical(const std::string& t, int& out) {
  std::size_t j = 0;
  if (j < t.size() && t[j] == '.') ++j;
  if (j >= t.size()) return false;
  const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(t[j])));
  if (c == 't') out = 1;
  else if (c == 'f') out = 0;
  else return false;
  return true;
}

}  // namespace

Namelist::Namelist(std::string group) : group_(lower(std::move(group))) {}

void Namelist::add(const char* name, const Type type, void* p, const int n, const int len) {
  variables_.push_back({lower(name), type, p, n, len});
}
void Namelist::add(const char* name, int* p, const int n) { add(name, Type::integer, p, n, 0); }
void Namelist::add(const char* name, float* p, const int n) { add(name, Type::real4, p, n, 0); }
void Namelist::add(const char* name, double* p, const int n) { add(name, Type::real8, p, n, 0); }
void Namelist::add_logical(const char* name, int* p, const int n) { add(name, Type::logical, p, n, 0); }
void Namelist::add_string(const char* name, char* p, const int len) { add(name, Type::string, p, 1, len); }

const Namelist::Variable* Namelist::find(const std::string& lower_name) const {
  for (const Variable& v : variables_)
    if (v.name == lower_name) return &v;
  return nullptr;
}

bool Namelist::read(const std::string& text) const {
  Cursor c(text);

  // ---- the group: the first line whose first non-blank character is
  // & followed by the name
  bool found = false;
  std::size_t line_start = 0;
  while (line_start < text.size()) {
    std::size_t j = line_start;
    while (j < text.size() && (text[j] == ' ' || text[j] == '\t')) ++j;
    if (j < text.size() && text[j] == '&') {
      c.set_pos(j + 1);
      const std::string name = c.name();
      if (name == group_ && (c.at_end() || !is_name_char(c.peek()))) {
        found = true;
        break;
      }
    }
    const std::size_t nl = text.find('\n', line_start);
    if (nl == std::string::npos) break;
    line_start = nl + 1;
  }
  if (!found) return false;

  // ---- assignments, up to the closing slash
  for (;;) {
    c.skip_blank();
    if (c.at_end()) c.fail("namelist group &" + group_ + " is not closed by /");
    if (c.peek() == '/') return true;
    if (c.peek() == ',') {  // separator left over between assignments
      c.advance();
      continue;
    }
    if (c.peek() == '&') {  // "&end", the old way of closing a group
      c.advance();
      if (c.name() == "end") return true;
      c.fail("unexpected & in namelist group &" + group_);
    }
    if (!is_name_start(c.peek())) c.fail(std::string("unexpected character '") + c.peek() + "'");

    const std::string name = c.name();
    const Variable* v = find(name);
    if (!v) c.fail("variable " + name + " does not belong to namelist group &" + group_);

    // optional subscript: (i) or (i:j), 1-based
    int first = 1, last = v->n;
    c.skip_blank();
    if (c.peek() == '(') {
      c.advance();
      std::string inside;
      while (!c.at_end() && c.peek() != ')' && c.peek() != '\n') {
        inside.push_back(c.peek());
        c.advance();
      }
      if (c.peek() != ')') c.fail("subscript of " + name + " is not closed");
      c.advance();
      std::string a, b;
      const std::size_t colon = inside.find(':');
      auto trim = [](std::string s) {
        while (!s.empty() && is_blank(s.back())) s.pop_back();
        std::size_t k = 0;
        while (k < s.size() && is_blank(s[k])) ++k;
        return s.substr(k);
      };
      if (colon == std::string::npos) {
        a = trim(inside);
        if (!parse_int(a, first)) c.fail("subscript of " + name + " is not an integer");
        last = first;
      } else {
        a = trim(inside.substr(0, colon));
        b = trim(inside.substr(colon + 1));
        if (!a.empty() && !parse_int(a, first)) c.fail("subscript of " + name + " is not an integer");
        if (!b.empty() && !parse_int(b, last)) c.fail("subscript of " + name + " is not an integer");
      }
      if (first < 1 || last > v->n || first > last) c.fail("subscript of " + name + " is out of range");
      c.skip_blank();
    }
    if (c.peek() != '=') c.fail("= expected after " + name);
    c.advance();

    // ---- values
    int index = first;  // next element, 1-based
    for (;;) {
      c.skip_blank();
      if (c.at_end() || c.peek() == '/' || c.peek() == '&' || c.at_assignment()) break;

      // repeat count
      int repeat = 1;
      {
        const std::size_t save = c.pos();
        std::string digits;
        while (!c.at_end() && std::isdigit(static_cast<unsigned char>(c.peek()))) {
          digits.push_back(c.peek());
          c.advance();
        }
        if (!digits.empty() && c.peek() == '*') {
          c.advance();
          if (!parse_int(digits, repeat) || repeat < 1) c.fail("bad repeat count for " + name);
        } else {
          c.set_pos(save);
        }
      }

      Item item;
      if (c.peek() == '\'' || c.peek() == '"') {
        const char quote = c.peek();
        c.advance();
        item.null = false;
        item.quoted = true;
        for (;;) {
          if (c.at_end()) c.fail("character value of " + name + " is not closed");
          const char ch = c.peek();
          c.advance();
          if (ch == quote) {
            if (c.peek() != quote) break;  // a doubled delimiter stands for itself
            c.advance();
          }
          item.text.push_back(ch);
        }
      } else {
        while (!c.at_end() && !is_blank(c.peek()) && c.peek() != ',' && c.peek() != '/' &&
               c.peek() != '!') {
          item.text.push_back(c.peek());
          c.advance();
        }
        item.null = item.text.empty();
      }

      for (int r = 0; r < repeat; ++r, ++index) {
        if (item.null) continue;
        if (index > last) c.fail("too many values for " + name);
        const int k = index - 1;
        bool ok = true;
        switch (v->type) {
          case Type::integer:
            ok = !item.quoted && parse_int(item.text, static_cast<int*>(v->p)[k]);
            break;
          case Type::real4:
            ok = !item.quoted && parse_real(item.text, static_cast<float*>(v->p)[k]);
            break;
          case Type::real8:
            ok = !item.quoted && parse_real(item.text, static_cast<double*>(v->p)[k]);
            break;
          case Type::logical:
            ok = !item.quoted && parse_logical(item.text, static_cast<int*>(v->p)[k]);
            break;
          case Type::string: {
            char* dst = static_cast<char*>(v->p) + static_cast<std::ptrdiff_t>(k) * v->len;
            std::memset(dst, ' ', static_cast<std::size_t>(v->len));
            std::memcpy(dst, item.text.data(),
                        std::min(item.text.size(), static_cast<std::size_t>(v->len)));
            break;
          }
        }
        if (!ok) c.fail("bad value '" + item.text + "' for " + name);
      }

      // one comma may follow an item; a second one is an empty item
      c.skip_blank();
      if (c.peek() == ',') {
        c.advance();
        // a comma right before the end of the list closes it
        continue;
      }
    }
  }
}

}  // namespace ermod
