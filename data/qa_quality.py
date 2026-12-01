"""Conservative checks for broken extractive QA labels, not a semantic judge."""


def quarantine_empty_qa_answers(rows):
    """Remove malformed QA targets while preserving every original row in a report.

    Applied only to training by callers. A literal span alone is insufficient:
    machine translation can align an answer to punctuation left by lost text.
    Numeric answers, names, minus signs and other meaningful spans remain intact.
    Copy/format tasks are excluded because punctuation can be their correct answer.
    """
    accepted, rejected = [], []
    for row in rows:
        if row['kind'] in ('translated_reading', 'real_reading') and not any(c.isalnum() for c in row['response']):
            rejected.append(dict(reason='extractive_qa_answer_has_no_letter_or_number', original=row))
        else:
            accepted.append(row)
    return accepted, rejected
