//! Typed projection of the original columns exposed by CASS message search.
use super::super::{QuillIndexError, QuillSearchSnapshot, invalid_state};
use crate::schema::{FieldKind, SchemaDescriptor};

/// Message fields from the publication that produced the search result.
///
/// Missing columns are absent in lexical metadata. The original message body
/// is indexed in CASS and its bounded preview is stored for display.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct CassStoredMessage<'a> {
    /// Agent that produced the message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent: Option<&'a str>,
    /// Normalized workspace identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace: Option<&'a str>,
    /// Original workspace path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace_original: Option<&'a str>,
    /// Transcript path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_path: Option<&'a str>,
    /// Message ordinal within the conversation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub msg_idx: Option<u64>,
    /// Stored creation timestamp.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<i64>,
    /// Conversation title.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<&'a str>,
    /// Character-bounded stored message preview.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<&'a str>,
    /// Source identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_id: Option<&'a str>,
    /// Origin category.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_kind: Option<&'a str>,
    /// Origin host.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_host: Option<&'a str>,
    /// Assigned conversation identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<i64>,
}

impl<'a> CassStoredMessage<'a> {
    pub(in crate::index) fn read(
        snapshot: &'a QuillSearchSnapshot,
        docid: u32,
        max_bytes: usize,
        include_preview: bool,
    ) -> Result<Self, QuillIndexError> {
        Self::decode(
            snapshot.keeper.schema(),
            max_bytes,
            include_preview,
            |field| snapshot.stored_field_bytes(field, docid),
        )
    }

    fn decode(
        schema: SchemaDescriptor,
        mut remaining: usize,
        include_preview: bool,
        mut stored: impl FnMut(u16) -> Result<Option<&'a [u8]>, QuillIndexError>,
    ) -> Result<Self, QuillIndexError> {
        let mut message = Self::default();
        for field in schema.fields.iter().filter(|field| field.stored) {
            // Bind by name so compatible CASS schemas may reorder columns or
            // extend the descriptor without reinterpreting field ordinals.
            let target = match field.name {
                "agent" => &mut message.agent,
                "workspace" => &mut message.workspace,
                "workspace_original" => &mut message.workspace_original,
                "source_path" => &mut message.source_path,
                "title" => &mut message.title,
                "preview" if include_preview => &mut message.preview,
                "source_id" => &mut message.source_id,
                "origin_kind" => &mut message.origin_kind,
                "origin_host" => &mut message.origin_host,
                "conversation_id" | "created_at" | "msg_idx" => {
                    if let Some(value) = stored(field.id)? {
                        charge(field.id, value.len(), &mut remaining)?;
                        let bytes = value.try_into().map_err(|_| {
                            invalid_state(
                                "CASS numeric column must contain eight little-endian bytes",
                            )
                        })?;
                        match (field.name, field.kind) {
                            ("msg_idx", FieldKind::U64 { .. }) => {
                                message.msg_idx = Some(u64::from_le_bytes(bytes));
                            }
                            ("created_at", FieldKind::I64 { .. }) => {
                                message.created_at = Some(i64::from_le_bytes(bytes));
                            }
                            ("conversation_id", FieldKind::I64 { .. }) => {
                                message.conversation_id = Some(i64::from_le_bytes(bytes));
                            }
                            _ => return Err(invalid_state("CASS numeric column type mismatch")),
                        }
                    }
                    continue;
                }
                _ => continue,
            };
            if let Some(value) = stored(field.id)? {
                charge(field.id, value.len(), &mut remaining)?;
                if !matches!(
                    field.kind,
                    FieldKind::Text { .. } | FieldKind::Keyword | FieldKind::StoredOnly
                ) {
                    return Err(invalid_state("CASS text column type mismatch"));
                }
                *target = Some(
                    std::str::from_utf8(value)
                        .map_err(|_| invalid_state("CASS stored text contains invalid UTF-8"))?,
                );
            }
        }
        Ok(message)
    }
}

fn charge(field_ord: u16, required: usize, remaining: &mut usize) -> Result<(), QuillIndexError> {
    *remaining =
        remaining
            .checked_sub(required)
            .ok_or(QuillIndexError::StoredFieldBudgetExceeded {
                field_ord,
                required,
                limit: *remaining,
            })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cass::field;
    use crate::schema::CASS_SEMANTIC_SCHEMA;

    #[test]
    fn typed_projection_preserves_numbers_sparse_fields_and_exact_budget() {
        let ordinal = u64::MAX.to_le_bytes();
        let created = (-4_i64).to_le_bytes();
        let read = |id| {
            Ok(match id {
                field::MSG_IDX => Some(ordinal.as_slice()),
                field::CREATED_AT => Some(created.as_slice()),
                field::AGENT => Some("λ".as_bytes()),
                field::PREVIEW => Some(b"".as_slice()),
                _ => None,
            })
        };
        let full = CassStoredMessage::decode(CASS_SEMANTIC_SCHEMA, 18, true, read).unwrap();
        assert_eq!(full.preview, Some(""));
        assert_eq!(full.agent, Some("λ"));
        assert_eq!(full.msg_idx, Some(u64::MAX));
        assert_eq!(full.created_at, Some(-4));
        assert!(CassStoredMessage::decode(CASS_SEMANTIC_SCHEMA, 17, true, read).is_err());
        let metadata = CassStoredMessage::decode(CASS_SEMANTIC_SCHEMA, 18, false, |id| {
            assert_ne!(
                id,
                field::PREVIEW,
                "metadata must not read the message preview"
            );
            read(id)
        })
        .unwrap();
        assert_eq!(
            serde_json::to_value(metadata).unwrap(),
            serde_json::json!({
                "msg_idx": u64::MAX, "created_at": -4, "agent": "λ",
            })
        );
    }

    #[test]
    fn malformed_columns_refuse_the_entire_projection() {
        for (field, bytes) in [(field::TITLE, &[255][..]), (field::MSG_IDX, &[0, 1][..])] {
            assert!(
                CassStoredMessage::decode(CASS_SEMANTIC_SCHEMA, 64, true, |id| Ok(
                    (id == field).then_some(bytes)
                ))
                .is_err()
            );
        }
    }
}
