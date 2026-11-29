-- The question the interviewer sent. NULL for tasks created before 012.
ALTER TABLE tasks
  ADD COLUMN question_text TEXT;