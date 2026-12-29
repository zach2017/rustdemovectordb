//! UTF-8-safe overlapping text chunker for ingesting long documents.
//!
//! # Why Chunking Matters in a Vector Database
//!
//! If you embed an entire 10-page manual into a single vector, all of its topics
//! average together and any specific question only matches weakly. Splitting
//! long documents into focused, overlapping chunks (e.g. ~400 characters with
//! ~80 characters of overlap) keeps each vector sharply focused on one idea
//! while ensuring sentences near chunk boundaries are not lost.

/// Default maximum chunk size in characters.
pub const DEFAULT_CHUNK_SIZE: usize = 400;

/// Default overlap between adjacent chunks in characters.
pub const DEFAULT_CHUNK_OVERLAP: usize = 80;

/// Splits `text` into clean, overlapping chunks without ever slicing in the
/// middle of a word or a multi-byte UTF-8 character.
///
/// # Example
/// ```
/// use rustdemovectordb::chunker::chunk_text;
///
/// let text = "First sentence is here. Second sentence follows closely. Third sentence ends it.";
/// let chunks = chunk_text(text, 45, 10);
/// assert!(chunks.len() >= 2);
/// ```
pub fn chunk_text(text: &str, chunk_size: usize, chunk_overlap: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let max_chars = chunk_size.max(50);
    let overlap = chunk_overlap.min(max_chars / 2);

    // Collect (byte_offset, char) pairs so we can slice `&str` safely even when
    // the input contains emojis or non-ASCII scripts.
    let char_offsets: Vec<usize> = trimmed.char_indices().map(|(idx, _)| idx).collect();
    let total_chars = char_offsets.len();

    if total_chars <= max_chars {
        return vec![trimmed.to_string()];
    }

    let mut chunks = Vec::new();
    let mut start_char = 0;

    while start_char < total_chars {
        let target_end_char = (start_char + max_chars).min(total_chars);
        let start_byte = char_offsets[start_char];
        let raw_end_byte = if target_end_char == total_chars {
            trimmed.len()
        } else {
            char_offsets[target_end_char]
        };

        let slice = &trimmed[start_byte..raw_end_byte];

        // If we haven't reached the end of the text, try to end the chunk on a
        // natural boundary (paragraph break, sentence end, or whitespace) so
        // chunks read cleanly when shown as citations.
        let chosen_end_byte = if target_end_char < total_chars {
            find_natural_break(slice)
                .map(|rel| start_byte + rel)
                .unwrap_or(raw_end_byte)
        } else {
            raw_end_byte
        };

        let chunk = trimmed[start_byte..chosen_end_byte].trim();
        if !chunk.is_empty() {
            chunks.push(chunk.to_string());
        }

        if chosen_end_byte >= trimmed.len() {
            break;
        }

        // Convert `chosen_end_byte` back into a character index and step back
        // by `overlap` characters for the next chunk.
        let end_char = char_offsets
            .binary_search(&chosen_end_byte)
            .unwrap_or(target_end_char);

        let next_start = end_char.saturating_sub(overlap);

        // Advance past leading whitespace at the overlap start, while
        // guaranteeing forward progress on every loop iteration.
        let mut adjusted_start = if next_start <= start_char {
            end_char
        } else {
            next_start
        };

        while adjusted_start < total_chars
            && trimmed[char_offsets[adjusted_start]..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
        {
            adjusted_start += 1;
        }

        start_char = adjusted_start;
    }

    chunks
}

/// Finds a natural break offset (in bytes) inside the second half of `slice`.
///
/// Prefers paragraph breaks (`\n\n`), then sentence terminators (`. `, `! `,
/// `? `, `\n`), then plain whitespace.
fn find_natural_break(slice: &str) -> Option<usize> {
    let min_offset = slice.len() / 2;

    if let Some(pos) = slice.rfind("\n\n")
        && pos >= min_offset
    {
        return Some(pos);
    }

    for marker in [". ", "! ", "? ", ".\n", "!\n", "?\n"] {
        if let Some(pos) = slice.rfind(marker)
            && pos >= min_offset
        {
            // Keep the punctuation mark at the end of the current chunk.
            return Some(pos + 1);
        }
    }

    if let Some(pos) = slice.rfind(char::is_whitespace)
        && pos >= min_offset
    {
        return Some(pos);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_stays_single_chunk() {
        let chunks = chunk_text("Short text fits easily.", 200, 40);
        assert_eq!(chunks, vec!["Short text fits easily."]);
    }

    #[test]
    fn long_text_splits_into_overlapping_chunks() {
        let text = "Rust prevents data races at compile time. \
                    Ownership ensures every value has a single owner. \
                    Borrowing lets functions read data without taking ownership. \
                    Vector databases store embeddings for semantic search.";
        let chunks = chunk_text(text, 100, 25);
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|c| !c.is_empty()));
    }

    #[test]
    fn handles_unicode_without_panicking() {
        let text = "Rust 🦀 supports UTF-8 strings safely. ".repeat(10);
        let chunks = chunk_text(&text, 60, 15);
        assert!(chunks.len() >= 3);
    }
}
