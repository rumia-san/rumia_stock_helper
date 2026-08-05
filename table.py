from wcwidth import wcswidth

def display_width(s):
    return wcswidth(str(s))

def pad_to(s, width):
    s = str(s)
    return s + " " * max(0, width - display_width(s))

def print_table(headers, rows, gap=2):
    col_count = len(headers)
    col_widths = []
    for i in range(col_count):
        w = display_width(headers[i])
        for row in rows:
            w = max(w, display_width(row[i]))
        col_widths.append(w)
    sep_str = " " * gap
    header_line = sep_str.join(pad_to(h, col_widths[i]) for i, h in enumerate(headers))
    sep = "-" * display_width(header_line)
    lines = [header_line, sep]
    for row in rows:
        line = sep_str.join(pad_to(str(row[i]), col_widths[i]) for i in range(col_count))
        lines.append(line)
    print("\n".join(lines))
