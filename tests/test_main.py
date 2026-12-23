import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document

import main


class UploadValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.pdf_path = Path(self.temp_dir.name) / "resume.pdf"
        self.pdf_path.write_bytes(b"%PDF-1.7\nmock pdf")

    @patch("main.PdfReader")
    def test_valid_pdf_is_accepted(self, reader_mock):
        reader_mock.return_value.is_encrypted = False
        reader_mock.return_value.pages = [object(), object()]

        validated = main._validate_uploads([str(self.pdf_path)])

        self.assertEqual(validated, [(self.pdf_path, 2)])

    def test_empty_upload_is_rejected(self):
        with self.assertRaisesRegex(main.UploadValidationError, "at least one"):
            main._validate_uploads([])

    def test_non_pdf_header_is_rejected(self):
        self.pdf_path.write_bytes(b"not a pdf")

        with self.assertRaisesRegex(main.UploadValidationError, "not a valid PDF"):
            main._validate_uploads([str(self.pdf_path)])

    def test_file_count_limit_is_enforced(self):
        uploads = [str(self.pdf_path)] * (main.MAX_FILES + 1)

        with self.assertRaisesRegex(main.UploadValidationError, "no more than"):
            main._validate_uploads(uploads)

    def test_file_size_limit_is_enforced(self):
        with self.pdf_path.open("wb") as pdf_file:
            pdf_file.write(b"%PDF-1.7\n")
            pdf_file.truncate(main.MAX_FILE_BYTES + 1)

        with self.assertRaisesRegex(main.UploadValidationError, "Each PDF must be"):
            main._validate_uploads([str(self.pdf_path)])

    @patch("main.PdfReader")
    def test_encrypted_pdf_is_rejected(self, reader_mock):
        reader_mock.return_value.is_encrypted = True

        with self.assertRaisesRegex(main.UploadValidationError, "password-protected"):
            main._validate_uploads([str(self.pdf_path)])

    @patch("main.PdfReader")
    def test_page_count_limit_is_enforced(self, reader_mock):
        reader_mock.return_value.is_encrypted = False
        reader_mock.return_value.pages = [object()] * (main.MAX_PAGES_PER_FILE + 1)

        with self.assertRaisesRegex(main.UploadValidationError, "no more than"):
            main._validate_uploads([str(self.pdf_path)])

    @patch("main._get_embeddings", return_value=object())
    @patch("main.FAISS.from_documents")
    @patch("main.RecursiveCharacterTextSplitter")
    @patch("main.PyPDFLoader")
    @patch("main._validate_uploads")
    def test_processing_builds_temporary_index(
        self,
        validate_mock,
        loader_mock,
        splitter_mock,
        faiss_mock,
        _embeddings_mock,
    ):
        validate_mock.return_value = [(self.pdf_path, 1)]
        document = Document(page_content="Python and SQL experience", metadata={"page": 0})
        loader_mock.return_value.load.return_value = [document]
        splitter_mock.return_value.split_documents.return_value = [document]
        faiss_mock.return_value = object()

        index, status = main.process_resumes([str(self.pdf_path)])

        self.assertIsNotNone(index)
        self.assertIn("1 PDFs into 1 searchable sections", status)
        self.assertEqual(document.metadata["source"], "resume.pdf")

    def test_processing_reports_validation_errors(self):
        index, status = main.process_resumes([])

        self.assertIsNone(index)
        self.assertIn("Upload at least one PDF", status)


class QuestionAnsweringTests(unittest.TestCase):
    def test_question_length_is_limited_before_model_call(self):
        result = main.ask_question("q" * (main.MAX_QUESTION_CHARS + 1), object())

        self.assertIn("no longer than", result)

    @patch("main._get_llm")
    def test_answer_includes_source_filename_and_one_based_page(self, llm_mock):
        vectorstore = Mock()
        vectorstore.similarity_search.return_value = [
            Document(
                page_content="Python experience",
                metadata={"source": r"C:\private\uploads\resume.pdf", "page": 0},
            )
        ]
        llm_mock.return_value.invoke.return_value = SimpleNamespace(
            content="The resume mentions Python [1]."
        )

        result = main.ask_question("What skills are listed?", vectorstore)

        self.assertIn("resume.pdf, page 1", result)
        self.assertNotIn(r"C:\private\uploads", result)
        vectorstore.similarity_search.assert_called_once_with(
            "What skills are listed?",
            k=main.RETRIEVAL_COUNT,
        )

    def test_empty_question_is_rejected(self):
        result = main.ask_question("   ", object())

        self.assertIn("Enter a question", result)


if __name__ == "__main__":
    unittest.main()
