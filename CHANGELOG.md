# Changelog

## v0.7.1 — 2027-01-02

- **Pillow 13.1.0** in place of 13.0.0. It repairs faults in reading and writing pictures, one critical and six high. It writes the picture of a page with other bytes, so the model gets another seed: the text of a page can differ a little from 0.7.0, as between two tries.
- **A TIFF without a resolution is read as a normal page.** Before, such a page counted as a large drawing, and the answer got a picture of the whole page that nobody needs.

## v0.7.0 — 2027-01-01

- **Only what is on the page is in the answer.** Before, the server compared each page with the text that the PDF or Office file holds, and added lines that the model left out. But a file can hold text that nobody sees: the cut-off part of a pasted form, text under a white area, the text layer of a scan. Such lines came into the answer. Now the text of the file is not used for a page that is read as a picture.
  - No lines are added, and no word is changed to the spelling of the file.
  - A page that fails is in `failed_page_numbers` and has no text. Before, it could get the text of the file. When no page of a document can be read, the document is refused.
  - A page that lost much of its text is not asked for a second time, and is not named.
  - Tables stand at the end of their page.
  - These fields are gone: `missing_text`, `missing_text_lines`, `picture_text`, `picture_text_lines`, `incomplete_pages`, `not_compared_pages`, `numbers_not_compared_pages`, `letters_without_font`, `lost_in_document`, `titles` and `fidelity` of `processing_log`, `asked_again` and `incomplete` of its `pages`, and `title_source` of the chunks.
  - The settings `SHREW_MISSING_TEXT`, `SHREW_FIDELITY` and `SHREW_FIDELITY_CORRECT` have no effect.
  - Workbooks, CSV files, text files and mails are as before: their text comes from the file.
- **The linked pictures of a document are not loaded.**
- **Less code for the same answers.** These parts are taken out:
  - The estimate of the largest dpi for a heavy page. A page that reaches a limit is drawn at 72 dpi. The limits stay.
  - The store for the pages of a broken conversion. A document that is sent again is read again from its first page. `SHREW_KEEP_PAGES_HOURS` and `SHREW_KEEP_PAGES_MB` have no effect.
  - The extra place for small files. All documents wait in one line, in the order of arrival. `SHREW_SMALL_FILE_MB` has no effect, and `/health` has no `small_file_places`.
- **The status fields say more.** `content_cut` has the `names` of the attached mails that were not converted, and `hidden_slides` the numbers of the hidden slides. The sentences in the text stay.
- **A picture that the model names more than once is in `images` one time.** The model can give several captions to one part of a page. Before, the answer had this picture two to five times. Now the one entry has all different captions and descriptions. Each caption keeps its place in the markdown, and all of them point to this entry.
- **A drawing always has a picture of the whole page.** Before, this was so only when the model marked the whole sheet as one picture. Now such a page gets one more entry in `images`, after all others. Its caption is the sheet number, and its description has the data of the title block and the captions of the views, all from the text of the page. A picture of the whole sheet that the model marked gets the number before its caption. The README says which page counts as a drawing.
- **Small pictures are in the answer.** Before, a picture under 1.5 % of the page had an entry in `images` without data. Now it has its picture. When a picture cannot be made, there is no empty entry: its caption and description are in the text, and `processing_log.pictures_not_made` names it.
- **The pictures of a drawing need about a tenth of the space.** They have 256 colours and at most 4,000 points on the long edge. The pictures of one public set with 43 large sheets were 163 MB in one answer, more than some clients take. The pictures of all other pages are as before.
- **The dates of a workbook are written as the sheet shows them**, in cells and in charts. A date that shows only a year is `1960`, and not `1960-01-01`. A date with year, month and day is `2031-03-04`, as before. Words beside a date are not lost, and a hidden time is not written.
- **A picture that could not be made has its true reason** in `processing_log.pictures_not_made`.
- **An answer that the model server stops for repeated text is not complete.** vLLM can end an answer with `finish_reason` `repetition`. Such an answer was taken as whole.
- **More short forms end no sentence in a summary**, for example "18 in.", "kg." and "hrs.".
- **An upload that is still being saved when the server stops leaves no document in the queue.**

**Known limits**

- A line that the model leaves out is not found and not named. Large drawings with very small text are read in part only.

## v0.6.9 — 2026-12-31

- **The summary of a document has its values whole.** Each full stop counted as the end of a sentence, also inside a number or a short form. So the document `summary` of a file with two or more pages could have "$472. 6 billion" for "$472.6 billion", "53." for "53.9%", and "the U. Department" for "the U.S. Department". This was so since September. Now a full stop ends a sentence only before a space and a new sentence, and not after a short form. Summaries that you stored can have this fault: convert such a file again when its summary matters. The text, the tables and the summary of a one-page file never had it.

## v0.6.8 — 2026-12-29

- **Error answers no longer contain internal details.**
- **Each refusal has one word for its cause.** The new field `reason` stands in the JSON answer and in the `error` event of `/v1/convert/stream`. The README has the list. The same sentence stands in `error` and in `detail`.
- **A document that is refused again each time has a 4xx code.** Before, these were 500, and clients sent the file again for nothing. Now 422: too large when unpacked, too many cell formats or picture points, more memory than the limit, a file that cannot be read, a file with a password. 413: a text file larger than `MAX_TEXT_MB`.
- **`pages` that are all outside of the document give 422.** Before, the answer was 200 without text (500 in the old pipeline). A range that only ends after the last page is good, as before.
- **The end by `SHREW_CONVERT_DEADLINE_S` is 500 with `timed_out`**, when the caller still waits. Before, it was 499.
- **`SHREW_WORKBOOK_MAX_S` counts processor time**, so a busy machine does not refuse a workbook. After twice this time on the clock, the reading ends too.
- **Each 503 has a word:** `model_backend_unavailable`, or `not_ready` with `Retry-After: 10` while the server starts.
- **A Word or OpenDocument file that shows its own file name keeps it.** Many documents print their name in the footer. The page had the name and the folder of the temporary file on the server, and the name that the author saw was lost. In `.doc` and `.rtf`, the page now has the name of the file that you sent.
- **`metadata.file_path` is the name of the file that you sent**, without a folder. Before, it was the path of the temporary file. A `.xls` that is a text (an export) has this name as its sheet name, as in Excel.
- **A damaged mail, workbook or PDF is refused with `not_readable`.** Some of them ended as an error in the server. A mail with one damaged date is read; before, it was refused. A damaged `.xls` does not come back as a text without sense.
- **No address is lost at the head of a mail.** An `.eml` line that is not a correct list, such as "Pump Team; a@b.org", comes as it stands in the file. Before, the address was left out, or the mail was refused.
- **One damaged page does not stop its PDF.** The other pages are converted, and `processing_log.page_notes` and the text name the damaged page. Before, the document was refused.
- **A page with little text is not called good when the model server goes away.** When no page got an answer from the model server, the answer is 503 `model_backend_unavailable`. Before, a document with only a short line, or a blank scan, was 200 with "transcription unavailable" as its text.
- **When the model server is away for some pages, the next try asks only for these.** The good pages stay in RAM after such an answer (a page has the status `transport_error`), with the same limits as after a break: `SHREW_KEEP_PAGES_HOURS`, `SHREW_KEEP_PAGES_MB`. Before, all pages were read again.
- **A short break of the model server costs no page.** Before a document ends, the pages with a broken connection are asked for again. For this, the server waits up to 60 seconds for the model server, also when a gateway in front of it answers 502, 503 or 504. A page that breaks the model server each time is still named in the answer. Pages that took too long are not asked for again.
- **Half an answer is not taken for a whole one.** A model server that stops can end its answers in the middle with code 200 (vLLM: `finish_reason` = `abort`, or an `error` object in the stream). The page is asked for again, as after a broken connection. Before, the old pipeline could store the half text as the page.
- **A lost sign in front of a number is named.** "σ ≤ 36 MPa" in the file and "σ 36 MPa" in the answer: `processing_log.missing_text` names the line, with `"numbers": [{"file": "≤ 36", "answer": "36"}]`. The text of the answer stays as it is. Before, such a line counted as complete. A sign can be lost when its font is not in the PDF: then the page picture has a gap.
- **Five losses that only a sentence in the text named are now in `processing_log.content_cut` too:** `charts`, `chart_data`, `mail_body`, `attached_mails` and `tracked_changes`. The sentences stay in the text.
- **`pipeline_mode=raw` gives `content_cut` and `page_notes` for text files, mails and workbooks.** Before, a cut table had only its sentence in the text.
- **The line with the attachments of a mail is `**Attachments:** NAMES`.** Before, it had the words "content not converted" in brackets. They are not in the mail.
- **The summary of a workbook without an answer of the model is only the list of its sheets.** The words "No summary was made." are gone; `doc_summary.mode_used` = `sheet_list` says it.
- **A word that a row or a head has more often than the answer is named.** The heads of a table over two years have "Jan Feb Mar" twice; an answer that had them once counted as complete. `processing_log.missing_text` now names the line, with `"numbers": [{"file": "Jan Feb Mar (2 times)", "answer": "Jan Feb Mar (1 time)"}]`. The text of the answer stays as it is.
- **A set check box or radio button without its mark in the answer is named.** The model writes the marks of some forms and leaves out those of others. `processing_log.missing_text` then has `"text": "☒ Seal is dry"` (a radio button: `◉`). When the picture shows the box as set and its label stands once on the page and once in the answer, the mark is also written in front of the label (`"added": true`). In all other cases it is only named.
- **PDFium 161 (pypdfium2 5.16.1) draws and reads the PDF pages.** Before: PDFium 153 (5.13.0). It has 13 security repairs.
- **Two values of a PDF that stand far apart in one string are two values in its text.** "3 0" in two columns of a table was "30" in the text that the answer is compared with. A hyphen that the file calls a soft hyphen stays: "SS-2541".
- **Text of a PDF that lies outside of the visible page is not taken.** A cropped page can still have the text of the part that was cut away. The answer had such lines under "From the file's own text: left out by the conversion", and `missing_text` named them. A word counts when a part of it is on the page.
- **A part of an Office file with a DTD is not read.** Office programs do not write one. The pages are converted, and `processing_log.content_cut` names what is missing.
- **Progress events have `pages_failed`**, the number of failed pages so far. `pages_done` still counts them.
- **A request with a missing or wrong field has a sentence in `error` and `detail`.** Before, `detail` was a list.

## v0.6.7 — 2026-12-29

- **The values of PDF form fields are read.** Before, the page picture showed a filled form with empty boxes, and no field of the answer said so. Text, lists, check boxes, radio buttons and the visible part of a signature are now on the picture. This also holds for texts and lists without a drawing of their own in the file, and for pages that a program took out of a longer form. Hidden fields and password fields are not on the picture and not in the text. A check box or radio button that is set but has no drawing in the file can still look empty. The model does not always write which check box is set. Convert filled forms again that an earlier version converted.
- **The values are compared with the answer.** A value of a text field or a list that the model left out is added with its line ("Shaft length 32.5 mm") or its label ("Rated flow: 73.25"). When the field shows another text than its value, only the text that it shows counts. A value that the model read well does not count as foreign to the file, and it is not corrected to a similar word of the page. When the model fails on a page, the text of the file that takes its place has the values too.
- **A damaged form does not stop its document.** When the fields cannot be drawn, the page is drawn without their values, as before, and the log has a warning.

## v0.6.6 — 2026-12-29

- **The text comparison opens only the requested pages and has a memory limit.** With `pages`, it also opened the other pages of the PDF. Each page now has the limits of its drawing (`SHREW_PAGE_MAX_MB`, `SHREW_PAGE_MAX_S`).
- **A comparison that failed is named.** `processing_log.fidelity.not_compared` is then a sentence. Before, the answer looked like that of a scan, which has no text to compare with.
- **The copy of a Word, PowerPoint or OpenDocument file without its tracked changes needs less memory.** Pictures and other parts go through in small pieces. The size limit of an unpacked file (`SPREADSHEET_MAX_UNCOMPRESSED_MB`) holds here too. A larger file is printed as it is, and `content_cut` names it as before.
- **A large workbook is ready in about half of the time.** The plain text of a table without joined cells is taken directly from it; before, the server parsed its own HTML again. A workbook with 390 pages of tables needed 26 s and needs 12 s now. The text is the same.
- **A large workbook is read in a process of its own.** Other requests do not wait for it. The process has limits for memory and time (`SHREW_WORKBOOK_MAX_MB`, 4096, and `SHREW_WORKBOOK_MAX_S`, 1800). A workbook over a limit ends with a sentence that names it. A workbook with less than 5 MB of XML is read as before.
- **A workbook with more rows than `SPREADSHEET_MAX_ROWS` needs less memory.** The rows after the limit are read and counted, but not kept, and their text does not count for the size limit of all texts. The answer is the same as before.
- **A formula without a stored result in a cell without attributes gets its mark.** Some programs write such cells. Before, the cell was empty in the text.
- **LibreOffice has a memory limit** (`SHREW_RASTER_MAX_MB`, 4096). An Office file over it ends with a sentence that names the limit. LibreOffice does not run beside the drawing of another long document.
- **Pictures of a workbook that cannot be read are named** in `content_cut`. Before, only the log had it.
- **The server says at its start when its limits do not fit into the memory of its container.** The README names values for a container with 6 GB.

## v0.6.5 — 2026-12-29

- **One oversized page does not stop its document.** Each drawing of a PDF page now has its own limits: 2,048 MB of memory and 30 s of processor time (`SHREW_PAGE_MAX_MB`, `SHREW_PAGE_MAX_S`). A page that reaches one is drawn again alone, then smaller, down to 72 dpi. If it cannot be drawn at all, it gets the text of the file, and the other pages are converted as usual. Before, the whole document ended with an error. New field `processing_log.page_notes`, with a sentence for each such page. Very large sheets (longer than 60 inches) are named there too, because their picture has less than 100 dpi. The old pipeline still ends with an error. New package: `pypdf`.
- **A heading at the top of a page is not lost.** When a page ended without a full stop, and the next one began with a heading and a text that starts with a number or a small letter, the text was joined to the page before, and the heading stood at the end of its page. Now a title that stands directly above its text starts a part of its own. On a scan, this holds for a title with a number.
- **More headings with a number are known:** "4.2 In service", "4.2 No load test", and headings with letters such as Ü, É or Б ("4.2 ÜBERSICHT"). Before, they were joined to the last sentence of the page before. The other way round, a written-out unit in capitals ("4.5 VOLTS") is no heading: the sentence over the page break stays in one piece.
- **A paragraph in CAPITALS or in another script is not taken for labels.** When the model puts the box of a figure over a text, sentences in it still count as text. Before, only words in small Latin letters were known as a sentence, so a warning in capitals, or a paragraph in Greek, Cyrillic, Arabic, Chinese or Japanese, stood in `picture_text` only. Now lines directly below each other that are full of words, with a full stop at the end of one, are text and are added when the answer does not have them. One short sentence alone (fewer than 8 words) stays a label.
- **A drawing process ends with its server process.** When a worker was killed while a page was drawn, the drawing went on until its page was finished, and nothing limited it.
- **CSV files with single quote signs keep their rows.** An inch sign at the start of a cell (`"4 in pipe`) opens a cell that is never closed. After 50 such lines, the rows that followed were put into one cell, and a large file took very long. Now each of these lines is read as it stands, without a limit. Such a line at the start of the file no longer hides which sign stands between the columns.
- **A name such as "Smith,John" is not cut in a file with semicolons or tabs.** When the heading has no comma, the commas in the rows are text.
- **`/health` does not say "ok" without a model name.** When `VLM_MODEL` is not set and the model server has not told its name, `vlm` stands in `unavailable`. The name is asked for once for all requests that wait; before, each one took a place of its own. When the model server does not have the model, all waiting requests get this sentence, not only the first.
- **No false note about a cut chart.** A note far below the data of a chart counted as a point of it, and `chart_points` was named as cut.
- **A chart whose cells are empty has its values.** An Excel file keeps a copy of the values in the chart. It is used now when the cells of the chart are empty; before, only when their sheet was missing.
- **A large grey picture with transparency needs less memory.** It stays grey until it is made smaller, as other grey pictures do. The result is the same.
- **When the model does not answer for a section, its text stands in the answer once.** Before, the end of the section before it stood there a second time.
- **filelock 4.3.0** in place of 4.2.1. It repairs 30 findings of the scanners, 5 medium and 25 low.

## v0.6.4 — 2026-12-29

It contains v0.6.2 and v0.6.3, which were not released on their own.

- **After a break, a long document goes on where it stopped.** Finished pages stay in RAM for up to 6 hours. The next request for the same file, with the same model and settings, uses them, and only the other pages go to the model. The answer is the same as without the break. The pages are deleted when the answer is delivered. `SHREW_KEEP_PAGES_HOURS=0` switches this off.
- **Text without a font is not lost.** LibreOffice leaves out letters that no font of the image has. The letters of an office file are now compared with those of its pages. Paragraphs with missing letters are added from the file and named (`letters_without_font`). At the start the log names the languages without a font.
- **Broken names are whole again.** The model sometimes puts a space into a rare name ("Odaly s"), and a search does not find it. When the text of the page has it only as one word, the pieces are joined and named in `fidelity.joined`.
- **Titles that the document does not have are named.** The model gives each chunk a title, and it stands as a heading in the markdown. `title_source` of each chunk is `document`, `model`, `not_checked` or `added`, and `processing_log.titles` lists the titles that the page does not have. The markdown stays as it is.
- **An estimated page says so.** Text that is added because the image has no font for it can come from any page of a text document. Its entry in `missing_text` has `page_estimated: true`.
- **Pages with a large picture are compared better.** When a large picture lies over a part of the text, the text beside it is compared with the answer now; before, the whole page was left out. The page stays in `not_compared_pages`. A page of sentences on a background picture, with an answer that has quite different words, is asked a second time.
- **A lost line is named also when a label in a drawing has the same text.** Before, it was only in `picture_text`, as a label, and it was not added to the page.
- **`missing_text` names fewer lines without need.** A formula counts as present when the file has the name of a Greek letter ("rho", "phiMn") and the answer has it as LaTeX (`\rho`, `\phi_{\text{Mn}}`). In three calculation reports, the list went from 272 lines to 93.
- **A number with another decimal point, comma or minus sign is named.** When the model wrote "15 gpm" for "1.5 gpm", nothing in the answer said so, because all its letters and digits were there. Now the line of the file stands in `missing_text` with `"added": false` and both readings: `"numbers": [{"file": "1.5", "answer": "15"}]`. A changed unit has this field too. "1,250" and "1250" count as the same number. This needs a file with text; a scan has nothing to compare with.
- **A table that the model gives as a picture keeps its rows.** Its text stood only in `picture_text`, as labels, and the document had a picture without text in its place. Now its lines are added at the end of the page. The labels of charts and drawings stay in `picture_text`.
- **Tags in the circles of a drawing are found in one piece.** In a piping drawing the letters often stand above the number in one circle, "XV" above "2207". `picture_text` had two labels, and a search for XV-2207 found nothing. Now `picture_text` has the entry `XV-2207` too, after the labels of its page. Only 2 or more letters above 2 or more digits in a closed circle without other text are joined. The same two words in three or more circles of a page are a kind and a size, and are not joined. No other text changes.
- **A small picture in a scaled block no longer hides the text of its page.** A PDF can hold a logo in a block that is made smaller. The server took the size inside the block for the size on the page. Then the whole page counted as a scan, and a line that the model left out was not named. The other way round, a scan in a block was not seen as a scan.
- **A last look before the answer.** After the pages are joined, all their words are counted once more in the finished document, also for scans. Text that a step lost is added at the end of its page and named in `lost_in_document`; a title of a scan is only named. Before, the caption of the second piece of a joined table was lost without a word.
- **A lost result is added, not only named.** A line with a formula was never added to the page, because a formula can be written in many ways. Now a line such as `Q = 0.16617 m^3/s` is added when its number (4 digits or more) is not on the page. A formula that is missing directly beside a lost line is added too.
- **A page that has its text is not called incomplete.** `incomplete_pages` was decided before the missing lines were added, so it also named pages whose text was whole after that. Now the finished page is counted. The page stays in `fallback_page_numbers`, because the added lines stand at its end.
- **First come, first served.** When all places (`PIPELINE_CONCURRENCY`) were taken, the next free place went to a waiting document by chance, in v0.6.1 too. So a small file could be overtaken again and again and wait for minutes. Documents are now served in the order of arrival, for `/v1/convert` and `/v1/convert/stream` together, in each worker process.
- **A small file does not wait behind long documents.** Each worker has one more place, only for files up to 1 MB. The long documents keep their places and their order, and the number of model calls at once stays the same. The pages of a small file are drawn beside those of a long document; before, it waited until each long document in front of it was drawn. New setting `SHREW_SMALL_FILE_MB` (`0` = no such place). `/health` shows the places in `concurrency.pipeline.small_file_places`, so `conversions.running` can be higher than `effective_limit`.
- **The progress events of `/v1/convert/stream`** have two new fields while pages are read: `pages_done` and `total_pages`.
- **Our image has its own small OpenCV.** The wheel from PyPI brings its own FFmpeg 8.1.1 (CVE-2026-135736 and CVE-2026-135743, critical) and OpenSSL 1.1.1k, which has no support any more. The image 0.6.0 on Docker Hub has them, 0.6.1 names the same wheel in its lock file, and an installation with `pip` still gets it. No video function is used, so these parts were never needed. Now `docker/build_opencv.sh` builds OpenCV 5.0.0 with only `core` and `imgproc`. The pages for the model are the same, byte for byte. The README shows how to have it without Docker.
- **No media player in the image.** Shrew needs none. The media player parts of LibreOffice and the plugins of GStreamer are deleted, in our image and in the Alpine recipe. A video on a slide is shown as a symbol, as before.
- **README, Alpine: no special step for `glib` any more.** Alpine 3.24 has repaired CVE-2026-58016 itself, in `glib` 2.88.4-r1. If your Dockerfile has the two lines for `glib` from Alpine 3.25, delete them.
- **README, Alpine: the recipe is for Alpine 3.25 now.** Its packages repair CVE-2026-111183 (GStreamer), which has no repair in Alpine 3.24. The small OpenCV is built in the recipe, so no FFmpeg is in the image. The finished image has no `pip`. The recipe works on Alpine 3.24 too: write 3.24 in the three lines with `FROM`.
- **Image scan (2026-12-27):** Trivy 0.77.0 names no critical and no high finding in the release image and in the image from the Alpine recipe. A second scan with Grype 0.124.0, which also reads the libraries inside the Python packages, names high findings there, most of them in PDFium. One critical finding (CVE-2026-111497) is in Brotli, which Pillow 13.0.0 brings with it; there is no repaired Pillow yet.
- **The calls to the model have their turn too.** In all versions before, a long document got its place at the model again at once after each call. In a test, 255 calls of long documents went before one call of a small file. Now the call that waits longest is next, in each worker process.
- **A table stands in the text where it stands on the page.** In `markdown`, all tables of a page came after its text. So a table of section 2 stood under section 3. Now it stands between the two lines that are above and below it in the file. When these two lines are not found, as on a scan, the table stays at the end of the page. `tables` and `semantic_chunks` do not change.
- **Plain text of a table with joined cells: each value stands in its column.** In `tables[].flat_text` and in the mode `raw`, a cell over two columns or two rows was written without its width. So the values after it stood under a wrong heading, in all versions before. In a table on one page, `markdown` and `tables[].html` were right.
- **Tables over several pages:** a long table keeps its head of two rows in each part, and a joined cell at the end of a page does not move the rows of the next page. Before, values could stand one column too far right, also in `markdown` and `tables[].html`.
- **A data row at the start of a page is not lost.** When a table without a head went over a page break, the row `12 | 3` was taken for a repetition of the first row `1 | 23`, and it was left out without a notice. The fault is also in v0.5.4 and v0.6.1. Rows are now compared cell by cell. So a repeated head does not stand between the data any more when the model gives it with other white space.
- **`fidelity.flagged[].closest` is the same in each run.** When two numbers of the file were equally near, one of them was named by chance.
- **Known limit:** a line that the model leaves out on a scan is not named, because a scan has no text to compare with. Seen at the top of a page, above the first heading. The versions before have it too.
- **Known limit:** in a scanned drawing, or in a drawing whose letters are lines, the tags in the drawing are not in the text, and no message says so. The versions before have it too.
- **Known limit:** in a table without a head, a first row on the next page that has the same text as the first row of the table is left out as a repeated head; capital letters, spaces and a full stop at the end do not count. v0.5.4 and v0.6.1 have it too.
- **Long tables are joined faster.** The HTML of a table was read again for each page. Now it is read once. A table of 10,000 rows on 200 pages needed 14 s for this step, now 5.3 s. The answer is the same.
- **A repeated table head is left out also when the model gives it with another full stop or capital letter.** Such a head stood as a row between the data. A sign or a point in front of the text still counts as another heading.
- **New field `rows_narrower_than_head` for each table.** It is `true` when more than half of the rows end before the last heading. In drawings and equipment lists the model sometimes leaves out an empty cell, and then values stand under a wrong heading. In a count on 268 tables with a head, the field was `true` for 11 and for no good table. It does not find each wrong table: one short row in a long table, or rows wider than the head, give no sign.
- **A large scan as a loose picture is read.** A scan of 36 x 48 inches at 400 dots per inch was refused, and the answer said "Make sure that the file opens". Now the memory decides: a picture of more than 179 million points that needs more than 1,200 MB (`IMAGE_MAX_MB`) is refused with its size and with what to do. A picture that is only one point wide or high is read, too. Large photos need less memory: 1.5 GB before, 1.1 GB now for 108 million points in colour. The pages of all pictures that were read before stay the same.
- **A workbook with a huge list of cell formats is refused.** Such a list can need much more memory than the file has on the disk. The limit for this list is 40 MB unpacked; the most that Excel allows is about 14 MB for the formats.
- **Tables over a page break are joined better.** A table that was joined from two pages did not get its third part when that part was the end of the table. A table with a caption of its own, such as "Table 4 Engine limits" without a sign after the number, was joined to the table before it.
- **Paragraphs over a page break are joined better.** A numbered section or step at the top of a page ("4.2 Installation", "4.2 INSTALLATION") was joined to the paragraph before it and was no longer a part of its own. A word that the page break cuts ("compo-" and "nent") is one word again when the document has it at another place; if not, its hyphen stays.
- **A picture stands on its own page.** When a section on another page had the same title as the caption of a picture, or a list of figures named it, the picture stood there and the title of the section was missing.
- **Pictures stand as a viewer shows them.** A photo from a phone that says "turn me" was read lying on its side. Black text on a transparent background was read as black on black. An animated picture or a photo with a preview gave more than one page. All of this is repaired.
- **A TIFF with more pages than `IMAGE_MAX_FRAMES` (500) says so.** The pages after the limit were left out without a word. Now `content_cut` has an entry `pages`, and the text has a sentence.
- **Text files, CSV files and mails that are not UTF-8.** Text in Windows-1252 (a CSV of Excel, for example) lost each letter such as "°", "±" and "µ", and UTF-16 text was not readable. Now the character set is found: a mark at the start, UTF-8, the set that an HTML file or a mail names, or Windows-1252. As in a browser, "iso-8859-1" means Windows-1252, so the quotation marks and dashes of Word stay; a name that is no usual character set does not count.
- **CSV files with a semicolon or a tab between the columns** were one column, or were cut at the decimal commas ("12,50"). A quotation mark that is not closed (`"4 in pipe`) took all rows after it into one cell. A cell with more than 131,072 characters stopped the file.
- **Mails:** the status part of a mail that came back ("Status: 5.1.1", with the address) is in the text now. Before, it was left out.
- **Workbooks: a duration has all its hours**, "40:00:00" and not "1 day, 16:00:00"; a duration below zero was wrong. A formula with an empty result no longer gets the mark "no stored value".
- **Charts of workbooks:** values without a category are in the table. Dates that only the chart holds are right in a workbook that counts from 1904. A chart with a series of more than 10,000 points says so (`chart_points` in `content_cut`).
- **The search for lost text finds more.** Three values at the same height on three pages ("1998.", "2001.", "2000.") were taken for page numbers and were not compared. Now a number that stands alone is a page number only when it grows with the pages. When the model leaves out a "not" in a long sentence, `missing_text` names the sentence. A short line such as "Operable valves" is no longer found inside "Inoperable valves". On 18,700 pages, the new rules named no line without need.
- **The answer of the model is read as UTF-8, byte by byte.** When the model server did not name the character set, letters such as "Å" were wrong or lost, and a rare line sign (U+2028) lost the words beside it. When the model server refuses a page, the log now has its reason.
- **The model server can start after Shrew.** Without `VLM_MODEL`, Shrew asked for the model name only once, at its start. If there was no answer, each request without a model name failed until a new start. Now Shrew asks again. When the model server does not have the model of a request, the answer names it.
- **An unknown `pipeline_mode` gives HTTP 400.** Before, a typing error such as "structred" silently used the old multi-stage pipeline.
- **One document cannot use all the memory.** The process that draws a document is stopped above 4,096 MB (`SHREW_RASTER_MAX_MB`), and only this document fails. The compose file has a memory limit for the container, `SHREW_MEM_LIMIT` (16 GB, with the scratch space); increase it if you have increased `SHREW_SCRATCH_SIZE`.
- **Multi-stage pipeline (`pipeline_mode=vlm` or `conventional`):** pictures of a page could get the number of another picture. Text that repeats itself, or that is cut at the token limit, was returned without a word; now `processing_log.unsure_pages` names the page. A TIFF with more pages than `IMAGE_MAX_FRAMES` is named in `processing_log.content_cut` and in the text. When the model cannot divide a section, its text is one chunk; before, the section was missing in `semantic_chunks`. A page that needs much more time than the pages before gets it.
- **Known limit:** when the model reads another letter in a repeated head, for example "rnax" for "max", the head row still stands between the data.
- **Known limit:** a table over more than 3 pages comes in parts, and each part with `continues` starts with the head of the table before it. So these rows stand there a second time. When the model took the first data row for the head (`<th>`) in a table without one, this data row stands there a second time too. Look at the first row of such a part before you add up a column.

## v0.6.3 — not released on its own, part of v0.6.4

- **Office files with Chinese, Japanese, Korean, Arabic, Thai or Hindi text:** the text was lost, and for the first three nothing in the answer said so. The image had no font for these scripts, and LibreOffice leaves out letters without a font. The image now has the Noto fonts (134 MB more). The README names them for Alpine and for an image of your own; look with `fc-list :lang=ja`, which must not be empty. Pages in English stay as they were.
- **A document whose client left gives up its place at once.** The server now also sees it for `/v1/convert`. It ends the call to the model, and the model server is free for the next document. Before, a call to a silent model server held one of the few places for up to 20 minutes, and `/v1/convert` went on to the end for nobody.
- **A lease folder that is deleted or cannot be used does not stop a conversion.** The folder is in `/tmp`, and a clean-up of `/tmp` can delete it. A call that waited for its turn then waited for ever, and only a new start helped. When the folder cannot be used, `VLM_CONCURRENCY` counts for each process, and the log says so.
- **An answer of the model that never ends has a time limit**, also when it sends one byte now and then.
- An unexpected error beside a streamed conversion, or a thread that cannot start, gives the place back.
- **The alarm for empty answers ends by itself.** After five empty answers of the model in a row, `/health` says `degraded` (503), and only a page with text ended that. A caller that waits for a healthy server sends nothing, so the server stayed out of work, also after a new start of the model server. Now the alarm ends 5 minutes after the last empty answer (`SHREW_EMPTY_ALERT_S`); if the model server is still sick, five answers bring it back.
- **`/health` counts all documents** also when the lease folder was deleted.
- **An office file that fails because the scratch space is full** gets HTTP 507 (try again), not 500. This is so on Alpine too, where LibreOffice 25.8 reports no error.
- **A table that goes over a page break keeps all its rows.** To join the two pieces, the model reads them again as one picture. It sometimes read only the longer piece, and the rows of the other one were lost: 36 rows in two calculation reports, and nothing in the answer said so. The joined table is now used only when it has each word and number of both pieces. If not, the server joins the rows itself. It then leaves out a repeated head of more than one line too, and keeps a row that the page break cuts as two rows. `processing_log.table_stitch.model_lost_text` counts these cases.
- **Results at the top or bottom of a page are no longer taken for headers.** When three pages or more had a line such as "UC = 0.4988" at the same height, with other digits, the server took it for a running header. When the model left it out, nothing named it. In five calculation reports, this was so for 504 lines. Now a header must be the same on pages near each other, and only its page number can change.
- **A full disk cannot cut a document without a word.** When the scratch disk was full, a document was sometimes returned with only its first part, and nothing in the answer said so. Now the answer is the whole document, or HTTP 507 (try again). There were two causes. An upload was cut when the disk became full in its last block (all images). LibreOffice 25.8 (Alpine) can leave only the start of its result and report no error: the server now looks at the end of each file that LibreOffice writes.
- **Slides and pages with a background picture:** their text is compared with the answer like that of any other page. Before, such a page was taken for a scan: lines that the model left out were lost, and only the page number was named (`not_compared_pages`). Text that lies behind a picture is still not trusted. A visible stamp on a scan ("Digitally signed by …") is text of the page, but it never stands for a page that the model failed on.
- **Signs in symbol fonts** (✓, ✗, ☑, →, Ω, ≤) are now also read as signs in .odt, .odp and .ppt, and in the fonts Webdings, Wingdings 2 and Wingdings 3. Circled numbers of these fonts (①, ❷) are read as numbers. A .ppt with such a font is printed by way of .odp; a line can break at another word there.
- **README, Alpine:** the whole way from the source to a checked container, with a complete Dockerfile, a user without rights, your own OpenCV build (which modules it needs), a CA of your own, and a command that shows whether your OpenCV prepares the same page images as the release.
- **The server process needs less memory.** glibc kept the memory of finished documents: under a heavy load the process grew to more than 2 GB in 45 minutes. The image now sets `MALLOC_ARENA_MAX=2`, and 10 seconds after a document ends, the free memory goes back to the system. Measured for one hour with 60 clients, a model with faults and a full disk: at most 701 MB, and 323 MB at the end (1,025 documents). On Alpine, which needs no setting: at most 432 MB, and 378 MB at the end (872 documents). There is no growth from document to document any more.
- **A damaged or made-up file cannot stop the server any more.** Some searches in the XML of slides, Word files, workbooks and mails began again at each start tag. With many starts and no end, a file of some KB took minutes, and the server did not answer in that time. Each part is now read once.
- **A small file cannot fill the memory through copies of its text.** A merged area, a link or a chart over a whole sheet, one text in very many cells, or many comments over one long text could need several GB from a file of some KB. Now each text is copied only as often as the answer shows it. A text that a workbook uses in many cells counts for each cell in `SPREADSHEET_MAX_UNCOMPRESSED_MB`. All sheets of a workbook count together. If the data of the charts of a workbook has more than 50 million characters, the chart names its source, and the data is in the cells. No text is lost: if a merged area is too large to repeat, its text is in its first cell.
- **Workbooks: what a cell shows is no longer lost.** "5 × 10⁶ N" was written as "5 × 106 N", a wrong number, and struck-out text looked valid. Now the text has `10⁶` and `~~45~~`. The words and signs of the number format are kept: `< 0.05` (before: 0.02), `±0.05`, "5 below limit" (before: -5), `B0-508-015` (before: 508015), "yes" (before: 1), "S5-0815 (checked)". If a format shows only one word for all values, the stored value stands beside it. *How to recognise an old document with this fault:* the converted text does not show it. Convert workbooks with units, tolerances or powers of ten again.
- **Workbooks: text that stands in no cell.** All kinds of a combined chart are in the answer (before: only the first). Data that only the chart holds, for example from another file that is gone, are read from the chart. Names with two levels ("2031 / Jan") are read too. The descriptions of pictures and the names of trend lines are read. A picture inside a cell is `[picture]`, not `#VALUE!`. Text boxes are now also in the text that `skip_extraction` gives.
- **Text files and mails: the text is now cut from the file.** The model wrote it again and changed it: a tag such as `<tool_call>` was gone and nothing in the answer said so, one-line JSON came back over several lines, a quotation mark was added, many headings stood there twice, and lost lines stood at the end of the page. Now each line of a txt, md, html, rtf, eml or msg file is in its place, letter for letter. The model gives only the titles, keywords, metadata and summary. A Markdown table in the text stays a Markdown table; `tables[]` still has its HTML. **For programs that read the answer: `figures` and `processing_log.missing_text` are always empty for text files and mails.**
- **Text in angle brackets is text.** The body of a mail that does not say its kind was read as HTML when it had `<p` or `<a ` anywhere, and then every tag in it was gone. Now it is HTML only when it is a whole HTML document. In PDFs and office files, a lost line such as `<tool_call>` is now found and added.
- **A number that has another unit in the answer is named**, also in a long line (PDFs with text of their own, office files). The model sometimes "corrects" the author. The line of the file is in `processing_log.missing_text` with `"added": false`; the answer is not changed.
- **Drawings with many labels:** `processing_log.picture_text` has up to 20,000 labels (before: 500), so that a search finds each drawing by its tags. Labels near the top and bottom edge of a drawing are in the list too; before, they were taken for headers and footers when two drawings had such labels at the same height.
- **Notes about something that is cut stand before the table**, not after it. Who reads only the start of a long text now sees them. The text also says how many pictures are left out.
- **No dead processes in a container that runs without `--init`.** LibreOffice leaves three or four ended processes at each conversion. The server was process 1 and did not collect them, so their number only grew until no conversion could start. Now process 1 only starts the server, passes `SIGTERM` and `SIGINT` on and collects them (14 MB more). `docker stop` and the exit codes are as before.
- `tests/soak.py`: hours of trouble for a real server, to find a standstill that only a new start ends.
- **Known limit of the corrected part numbers:** the picture of an older table can show an older part number. When the model leaves out the row of the text, the new part number of the text can be written into the row of the picture. The entry in `restored` shows each such change.
- **A crash of LibreOffice does not fail the document.** About 1 of 100 first conversions in a fresh container crashed by chance. After a crash there is now one second try with a new profile, and the log names it.
- **Lists on slides stay lists.** Slides can have bullets with a positive first-line indent. LibreOffice 25.8 (Alpine 3.24) printed no space after these bullets, and about 38 % of the lines were no list items in the answer. No text was lost. The copy for LibreOffice now has the usual indent. This does not work for `.ppt` and `.odp` files, and not when only the layout of the slide has the indent.
- **Error texts say what is wrong, the effect, and the next step.** HTTP codes, the values of `reason` and the names in JSON are the same as before. The words that callers sort errors by, such as "timed out" and "Unsupported file type", are in the new texts too.
- **README corrected:** The default of `SECTION_MAX_TOKENS` is `6000`. The default contract is `v0.6`.

## v0.6.2 — not released on its own, part of v0.6.4

Fix: text that the server holds is no longer lost.

- **Workbooks and CSV:** pages and tables are built straight from the cells. Before, the model wrote every table again; on a wide number table it repeated itself, the page failed, and the cells were gone. A made-up cost export had 0 of 685 different numbers in the answer, and now has 685. One model call remains, for summary and metadata.
- **Text files** (txt, md, html, rtf, eml, msg): when the model fails on a block, the block's own text is in the answer, and the page is marked. When the model server answers for no block at all, the request ends with an error instead of an empty document.
- **Cells:** all stored digits are kept. Percent and currency signs, leading zeros and brackets for negative amounts follow the number format. A formula without a stored value has a visible mark (before: an empty cell). Chart sheets and cell notes are read. Hidden sheets, rows and columns are named. Empty rows and columns are left out. A sheet with a very large declared size has no scan limit any more (`SPREADSHEET_SCAN_CELL_BUDGET` is gone).
- **Lines that the model leaves out** (PDFs with text of their own, office files, text files): each page is compared with the file's own text. A missing line is added at the end of its page and named in `processing_log.missing_text`. In 67 made-up PDFs with 8,705 lines of body text, the released server left out or broke 24 lines. A line whose words are there but not its number ("7.2" of a clause, a rank in a table) is named: all 144 of 144 in a test. A page with less than half of its text is asked for a second time, and is named in `incomplete_pages` when it stays so. A page that the model fails on gets the PDF's own text. Labels inside a figure are only listed, in `picture_text`. `SHREW_MISSING_TEXT=report` adds nothing; `0` turns the check off.
- **Empty answers for every page:** the request ends with HTTP 422 and the reason `model_empty_answers`, when two or more pages have something to read. Before, the answer was a document without content.
- **Text beside a figure caption** is no longer lost. When a page ended with a figure caption, the text at the start of the next page was joined to it, and the Markdown then left out both. A paragraph with the caption as its title was lost in the same way. This fault is older than this version, and no log named it.
  *How to recognise an old document with this fault:* a page ends with a figure caption, and the start of the next page is missing in the Markdown, or that page is empty. The text is still in `semantic_chunks`, in a part that covers both pages.
- **Changed rule: the server no longer rewrites tags and codes.** Until v0.6.1 it replaced a code that is not in the file's text by a similar one. A tag inside a picture is never in the file's text, so a right "P-1" became "P-2", and "5x5" became "555". A number with its unit attached ("460V", "12.5mm") could change too; a number that stands alone never did. Now only long names are corrected, and only when all digits are the same. Codes and numbers are named with the nearest one from the file.
  *How to recognise an old document with this fault:* the converted text does not show it. At risk are PDFs with both text and scanned pages, and PDFs and Office files with plots, diagrams or screenshots, converted with v0.6.1 or older. Compare the tags with the page, or convert the document again.
- **Numbers with a look-alike character in Word and PowerPoint files get the spelling of the file.** The server makes the page picture from the file, so it has the exact text; the model reads the picture and writes "OBQl-5088" as "CBQI-5088". A number is changed only when look-alike characters are the only difference (0 O Q C o, 1 l I i, 5 S s, 8 B, 2 Z z, 6 G), the whole line of the file stands at this place with two or more other words that are the same, and one spelling is possible. Two similar numbers on a page, or the text of a picture: no change. In a table row also other wrong characters are repaired, see "part numbers in tables". **Not all wrong numbers are repaired:** the others are named in the answer. **In PDFs, only long names are corrected, and only when all digits are the same; other differences are named**, because the text of a PDF can be wrong. Each change is in `processing_log.fidelity.restored` with page, old and new. Counted on 19 made-up files with hundreds of difficult part numbers: 361 changes, 0 wrong. (The rule of v0.6.1 had 4 wrong of 17.) On the same files 7 more numbers that differ from the file are named in `fidelity.flagged` and were not changed. `SHREW_FIDELITY_CORRECT=0` turns it off.
- **`processing_log.fidelity` is in the answer.** The README described it, but the server left it out. It names, for example, a project number that the model read wrongly.
- **Drawings:** a page that is only a picture for the model gets all visible text that the file has for it (number, title, tags). Before, nobody could find such a drawing by its number.
- **Known limits of the comparison:** a label at the edge of a figure, or a line in a font with unusual marks, can be added as a missing line although it is no lost text. The same can happen with a small piece of a formula. In 53 pages of public papers that were 7 lines. Many more pieces of formulas are only named, without need. A formula whose characters are stored out of order ("20062.12" for "(2)(1.62)(200)") is only named too. In 29 pages of calculations 3 lines were added, and none of them was a piece of a formula. A lost sentence that is very much like another sentence of the page is only named, not added.
- **PowerPoint with Calibri or another font that is not in the image:** the pages had gaps in the words and letters on each other, because LibreOffice got a typewriter font as the replacement. "Sales" became "Sal es", and "OL-3391" was read as "QL-3391". The server now gives LibreOffice its own font rules; no new package is needed. Fixed-width fonts such as Consolas are covered too. The image needs one usual font package (Liberation, Carlito, DejaVu or Noto); the server writes a warning at the start when it finds none. With Carlito and Caladea, the pages also keep their line breaks. Word files did not have this fault. Seen in the release image and on public Alpine.
  *How to recognise an old document with this fault:* a presentation with gaps inside words in the converted text. A wrong letter in a number does not show. Convert presentations again.
- **Speaker notes** of a presentation are in the text, under the title "Speaker notes" at the end of the slide's page. **Hidden slides** are converted too, and are named. Before, nothing said that they were left out.
- **Tracked changes** in Word files (.docx, .doc, .odt): the text is as it is after the changes, and one line says that the file has them. Before, deleted and new text stood side by side: "45" changed to "54" was read as "4554".
  *How to recognise an old document with this fault:* the converted text does not show it. Convert Word files that had tracked changes again.
- **Comments** of Word files (.docx, .doc, .odt) and of slides are in the text, under the title "Comments".
- **The caption of a table is in the Markdown.** "Table 1. Leak rate of each valve" was only in `tables[].caption` when the model put it nowhere else, and the check for left-out lines did not see that. The same is true for a line that stood only in the description of a table or a figure, and for a heading above a figure.
  *How to recognise an old document with this fault:* a table without its caption above it.
- **Mails (.msg, .eml):** a body that Outlook stores only as RTF, or as HTML inside RTF, is read. Before, the whole body was missing, and nothing said so. A body that cannot be read has a clear line. When the plain part of a mail holds less than its HTML part ("your program does not show HTML"), the HTML part is used. Each text part of a mail is read, not only the first. A mail can hold its text two or three times (plain, HTML, RTF); lines that stand only in another version follow under "Only in another version of this mail's text". An attached mail is converted with its text, down to five levels. Names in the code page of the mail are right, and mail addresses stand beside the names.
  *How to recognise an old document with this fault:* a mail with subject and names, but without text.
- **Mail attachments** are named with the note "content not converted".
- **Text of a number format:** a cell with 42 and the format `"P-"000` is "P-042" (before: "42"), and `"EUR"` or `" mm"` stay with the number. Nothing is added when the format shows the value divided by 1000.
- **Signs in the fonts Symbol and Wingdings** (Ω, ≤, ✓, →) are read as signs in .docx, .pptx and workbooks. Before, "→" was the letter "à", and "✓" was "ü".
- **Word and PowerPoint, part numbers in tables:** a long part number (8 characters or more, with letters) also gets the spelling of the file when up to two characters differ in another way than a look-alike ("I818-0717-I0" for "IS18-0717-l0"). This is done only when the row fits one line of the file and no other, two other entries of the row are exactly the same, and no similar number stands in the file. Amounts, dates and values with a unit are never changed in this way. Before, such a number was only named, and it also kept the other numbers of its row from their spelling.
- **Known limits of Office files and mails:** signs in symbol fonts are still letters in .ppt, .odt, .odp and in the font Webdings. A part number in a sentence with another wrong character than a look-alike one, a number of less than 8 characters, or one with a second similar number in the file stays as the model wrote it; the line of the file with the right number is in `processing_log.missing_text`, except for a running header or footer. The numbers inside a chart of a slide are in `images[].description`, and `picture_text` names the ones that the model left out. A running header or footer of a page can be left out. The title of a scan can be in `metadata` only.
- **Known limits of the model:** the description of a drawing can be wrong; in a test a made-up floor plan was called a metal plate. A part of a page can get a title that is not in the file, and a heading can stand twice, as title and as text. A table stands at the end of its page when the model does not say where it belongs. When the model gives a complete answer without content for a scan that does have text, the server cannot tell it from a blank form: the answer has the note and the picture of the page, and no error. In 387 pages this did not happen for a page with text.
- **Workbooks in the "Strict Open XML" format** are read. Before, the answer was empty, with HTTP 200 and no error, because the library finds no sheet in such a file. *How to recognise an old document with this fault:* a workbook with no text at all.
- **Text boxes and shapes** on a sheet are read. Before, their text was lost, and nothing named it.
- **A file with content never gives an empty answer with HTTP 200:** the new reason `no_text` (HTTP 422) names it, also for a scan of one page. A page where the model finds nothing to read, such as a blank form, is no error: the answer has the picture of the page and the note "the model found no text on this page".
- **Large workbooks** are read faster: hidden copies of pivot data are no longer loaded (two budgets: 30 s and 22 s before, 8 s now). A copy whose data is in no sheet is named in `content_cut`.
- **`/health` shows `server_version`**, in every state.
- **A document could fail with status 500 when `/health` was asked at the moment of its arrival.** The server took the marker file of the new document for one of a dead process and deleted it. This no longer happens. The fault is in the code since v0.3.7.
- **The server stood still when very many documents came at once.** Each document that waited in `/v1/convert` held a thread, and so did each open stream. With more of them than threads (processors + 4, at most 32), the document whose turn it was found none. No document got an answer, also not after the callers had left; only a new start helped. Now all are converted, one after the other. A stream whose client leaves while it waits gives up its place at once. v0.6.1 has this fault too: with 28 processors or more it needs more than 32 documents at the same time.
- **A disk that stands still no longer stops the server.** The run telemetry and the lease files can be on a disk (`SHREW_TELEMETRY_DIR`, `SHREW_CONCURRENCY_DIR`). The server wrote and read them on the event loop, so while the disk did not answer, no request got an answer. Now only the documents wait that need the disk. `/health` waits at most 1 second, shows the last known state, and names what gave no answer in `concurrency.no_answer_from`. The log goes to the standard output of the process and can still wait for Docker: use the log option `mode: non-blocking` when that disk is slow.
- **`/health` answers after one second at the latest when the model server is silent.** Before, each question waited 5 seconds, one after the other, and other requests waited too. The status stays "ok" when the model server was good before; `vlm_readiness.age_s` shows how old its last good answer is.
- **New fields:** `server_version`, `model`, `contract` at the top level; `processing_log.failed_page_numbers`, `fallback_page_numbers`, `content_cut`, `workbook`, `missing_text`, `missing_text_lines`, `picture_text`, `picture_text_lines`, `incomplete_pages`, `not_compared_pages`, `fidelity.restored`; `processing_log.pages[].source`, `model_status`, `asked_again` and `incomplete`. No field changed its name. `gates.fallback_pages` now also counts text pages that have the file's own text.
- `SPREADSHEET_MAX_ROWS` can be set. It is also the limit for CSV.
- The version stands in one place, `app/__init__.py`.

## v0.6.1 — 2026-12-18

Fix: the `tokenizers` requirement is now `>=0.20,<1`. tokenizers 1.0 removed `Tokenizer.encode`, which the blank-page gate and the token budget call, so a fresh install of v0.6.0 could fail on those. No other change. The v0.6.0 Docker image is unaffected.

## v0.6.0 — 2026-12-15

New model contract `v0.6`, for the model published as shrew-ocr-preview v0.6. It behaves exactly like `v0.5` (same prompts, decode settings and gates; the model was evaluated under the round name `r09`, which is also accepted and means `v0.6`). `v0.6` is the default. `v0.5` and `v0.4` stay accepted; `SHREW_CONTRACT=v0.5` serves a v0.5 model. `/health` and `processing_log.decode` name the active contract.

/tmp tmpfs default raised from 64m to 1g (measured peak 48 KB; no document data).

Filler-ban plugin pin: the xarg below needs `shrew-vllm-filler-ban` v0.1.1 (commit 629889b0) on the vLLM server. A server without the plugin ignores the field.

Sends vllm_xargs {filler_max_run: 3} on every structured page so a vLLM server with the shrew filler-ban plugin blocks a 4th dot in a leader run (SHREW_FILLER_MAX_RUN, 0 = off).

Pages are turned upright before the VLM call when the orientation detector (CNN v4, shrew-training #791) is confident (turn not 0, confidence at least 6.366). Boxes for a turned page are mapped back into the original page frame. Each page records its detection in `processing_log.pages[].orientation` (v0.5). `SHREW_AUTO_ROTATE=0` turns the detector off.

## v0.5.4 — 2026-11-30

Security update for Alpine builds: glib CVE-2026-58016 (critical). No code, API or
output changes.

- **Alpine / musl recipe (README):** Alpine 3.24 ships glib 2.88.4, which has
  CVE-2026-58016 (an out-of-bounds read in GDBus introspection XML parsing). The fix is in
  glib 2.90 and was never backported to 2.88. LibreOffice and `py3-opencv` both depend on
  glib, so the recipe now installs glib 2.90.2-r0 from Alpine v3.25 main, pinned by
  version, before anything else. It also runs `apk upgrade` first, so an older base
  image's packages (for example zlib) are brought up to date.
- The README adds a check: which installed packages need glib, the installed glib
  version, and a grype command that must show no glib finding.
- Checked on Alpine 3.24 (Python 3.14, Alpine OpenCV 4.12): the test suite passes, a
  one-page PDF and a .docx (through LibreOffice) convert, and grype reports no glib
  finding.
- **Known, not fixed here:** on Alpine 3.24, `py3-opencv` also pulls in ffmpeg 8.1.3,
  which grype reports with two critical CVEs (fixed upstream in FFmpeg 9.1). Alpine's
  9.1 build (v3.25) changes the library major versions that 3.24's OpenCV links
  against, so it cannot be pinned in the way glib is. shrew-server does not use
  OpenCV's video I/O; an OpenCV build without `videoio` avoids ffmpeg entirely.
- **Docker image (Debian):** not affected. Debian fixed this CVE in trixie's glib
  2.84.4-3~deb13u4; the image upgrades its packages at build time and already carries
  deb13u5.

## v0.5.3 — 2026-11-21

Uploaded documents stay in memory only (README "Data handling").

- All temp files (the upload, the multipart buffer, rendered pages, LibreOffice output and
  profile, crops, output dir) go to `SHREW_SCRATCH_DIR` (default `/dev/shm/shrew`).
  `tempfile` and `TMPDIR` are redirected process-wide, so libraries and child processes
  follow.
- The server refuses to start unless the scratch dir is tmpfs/ramfs.
  `SHREW_ALLOW_DISK_SCRATCH=1` overrides this. The same rule covers `SHREW_RAW_DUMP_DIR`.
  `/health` reports a `scratch` object.
- A full scratch dir fails that request with HTTP 507 (`reason: scratch_full`), never a disk
  fallback.
- LibreOffice runs with `HOME`/`XDG_*` in its per-call profile. Font caches are warmed at
  image build.
- Compose: read-only root filesystem, tmpfs `/scratch` (sized from measured peaks) and `/tmp`.
- Run telemetry and VLM-slot leases stay in the system temp dir (no document content).

## v0.5.2 — 2026-11-14

Security update: dependency pins only. No code, API or output changes:
the same documents send byte-identical requests to the model and return the
same responses as 0.5.1 (checked on 8 PDFs, 54 pages, with a recording mock).

**Python packages (image and `pip install`):**
- `pip` (image tooling) 26.2.2 → **26.3**. pip's private copies of
  `urllib3` (2.7.0 → 2.8.0; 2 high, 1 medium) and `msgpack` (1.1.2 → 1.2.4;
  2 high) are fixed in this release. The installed `urllib3` was already 2.8.0.
- `soupsieve` 2.10 → **4.0.1** (2 high, 1 medium; 4.0 is the first release
  that fixes both highs). `beautifulsoup4` 4.15.0 supports it unchanged.
- **Alpine / minimal installs:** upgrade pip in the venv too
  (`pip install pip==26.3`, now in the README recipe) — distribution pip
  packages carry the vulnerable copies (Alpine 3.21 ships pip 25.0.1).

**Base image:** `python:3.12.15-slim-trixie` → `python:3.12.16-slim-trixie`,
rebuilt so `apt-get upgrade` picks up Debian's fixes for `apt` / `libapt-pkg`
(1 high) and `zlib1g` (2 high). Every remaining Debian finding has no fix
published yet.

**Known, not fixable by an upgrade yet:** pip 26.3 still vendors a copy of
`pkg_resources` from `setuptools` 70.3.0, which scanners report as setuptools
70.3.0 (1 high, 1 medium, 1 low). The high (CVE-2025-47273) is in
setuptools' package-index module, which pip does not ship. The installed
`setuptools` is 84.1.0. No pip release vendors a newer copy.

| Image scan (trivy) | v0.5.1 | v0.5.2 |
|---|---|---|
| Python packages | 11 (7 high), all fixable | 3 pip-vendored setuptools (1 high), no fix released |
| Debian packages | 674 (1 critical, 141 high), 27 fixable | 647 (1 critical, 137 high), 0 fixable |

## v0.5.1 — 2026-11-14

Fix: blank pages no longer fail under the v0.5 contract.

- On a blank page the first pass could hallucinate until the loop guard
  stopped it; the retry then correctly returned almost nothing, and the
  coercion-density gate (< 300 content chars and < 2% of the first pass)
  failed that correct answer as slop. Under `v0.5` the gate now measures the
  page's ink on the page render — the fraction of pixels darker than their
  local background, so paper tint, yellowing and shading do not count — and
  accepts the short retry as `ok_coerced` when ink is below
  `SHREW_BLANK_INK_MAX` (default `0.0048`). Pages with ink keep the gate.
- The bound is measured, not chosen: across OHR-Bench (8,561 pages) and
  OmniDocBench (1,651 pages), no page carrying 300 or more characters of real
  text is below 0.0048, while blank tinted, aged and hole-punched pages reach
  0.0044. Replaying a saved OHR-Bench run of the v0.5 model: 42 failed pages
  become 39 (three blank pages); OmniDocBench results are unchanged.
- New, additive: `processing_log.pages[].near_blank` (`{ink, max,
  content_chars}`, `null` unless the exemption applied).
- `v0.4` is unchanged. No new dependency (the measurement uses OpenCV and
  NumPy, already required). No configuration change is needed; an
  out-of-range `SHREW_BLANK_INK_MAX` stops the server at startup.

## v0.5.0 — 2026-11-14

Server for the **shrew-ocr-preview v0.5** model. The server now speaks two
model contracts, `v0.5` and `v0.4`, named after the model's release line.

**Compatibility: v0.5.0 defaults to the v0.5 model contract; set
`SHREW_CONTRACT=v0.4` for v0.4/v0.4.1 weights.**

**Upgrade notes — read before upgrading.**
- **The default contract is `v0.5`.** If you serve a v0.4 or v0.4.1 model,
  set `SHREW_CONTRACT=v0.4` (or send the form field `contract=v0.4`). Under
  `v0.4` the requests sent to the model, the response shape and `/health` are
  byte-identical to 0.4.1.
- **`bbox` is four corners under `v0.5`** (breaking for clients that read
  boxes): `tables[].bbox` and `images[].bbox` are
  `[[x,y],[x,y],[x,y],[x,y]]` (top-left, top-right, bottom-right, bottom-left
  of the element's own reading frame, 0-1000 page coordinates) in place of
  `[x0, y0, x1, y1]`. There is no second box field.
- Serve the v0.5 model with `--max-model-len 32768`; `/health` is `degraded`
  below 30,000.
- Under `v0.5` the summary modes `model` and `summary_of_summaries` run as
  `contract_sos`.
- Docker Compose: `SHREW_CONTRACT`, `SHREW_FIGURE_CHECK`, `SHREW_HEADING_FIX`
  and `SHREW_LATEX_WRAP` are now passed from `docker/.env` to the server.
- The bundled llama.cpp stack (`docker-compose.ocr.yml`) now downloads the
  v0.5 GGUF files (revision `v0.5`) and runs the `v0.5` contract. Rebuild it
  (`--build`) to get the new model. llama.cpp reports no token usage while
  streaming, so there the runaway cut is the 60,000-character cap.
- A malformed `SHREW_CONTRACT`, `SHREW_LATEX_WRAP` or
  `SHREW_LATEX_WRAP_MIXED` stops the server at startup.
- New dependency: `tokenizers`.
- The README has a minimal (no PyTorch) install and an Alpine / musl recipe;
  the default pipeline does not need the `figures` extra.

**v0.5 contract.**
- Prompts are commands: the system turn is the bare command
  (`structured_extraction` for pages and text, `classify_figure` for figure
  crops, `fix_headings` for the heading outline). The user turn is the image
  alone, or one text part. Image preprocessing is unchanged.
- Decode is the 0.4.0 recipe from the same knobs (first pass 0.4 /
  presence penalty 0.3, un-enforced retry, fixed seed policy).
- New output: `tables[].description`; `images[].chart_data`
  (`{header, rows, values?, precision?}`) when the model emits one;
  `processing_log.pages[]` with one record per page (status, bucket, model
  calls, loop flags, and a per-call `trail`).
- Document passes, on by default: **figure check** (crops the model classifies
  as page artifacts are dropped), **heading fix** (heading levels repaired
  over the document outline, accepted only when no heading text changes) and
  **LaTeX wrap** (bare LaTeX gets math delimiters; nothing else is edited).
  Switches: `SHREW_FIGURE_CHECK`, `SHREW_HEADING_FIX`, `SHREW_LATEX_WRAP`, and
  the form fields `figure_check` / `heading_fix`.
- `app.compose.compose_markdown(page_json)` is the server's page markdown as a
  pure function, for external scorers (spec: `app/compose.md`).

**Token budget (v0.5).** Every request satisfies prompt + image + `max_tokens`
<= 30,000, the budget the model was trained under.
- Image tokens are computed exactly from the size of the image that is sent;
  an unreadable size is charged the maximum (7,152).
- Prompt tokens are counted with the tokenizer the serving stack uses
  (vendored and hash-checked), including the chat template's handling of its
  task tags and of plain-string text content. If the tokenizer cannot be
  loaded the count falls back to UTF-8 bytes, an upper bound.
- Text pages are bounded at 3,500 tokens as well as 11,000 characters, so
  dense scripts (CJK) no longer overrun. A line over the bound is split at
  sentence ends, then whitespace, then token boundaries; it is never refused
  or truncated. Embedded base64 `data:` payloads are replaced by
  `[payload removed]` (`SHREW_V05_STRIP_DATA_URIS=0` keeps them).
  `processing_log.text_pagination` reports pages, split lines and removed
  payloads.
- `/health` adds `budget_v05`.

**Loop guard (v0.5).** The 0.4 guard (2,000-character window) stays; v0.5 adds
content-aware guards and takes the runaway cut in output tokens.
- Guards: a repeating block (`periodic`; numbered rows that only count up
  get a longer allowance), repeated lines (`repeated`), and short numeric
  cycles (`numeric`). A dense table that is correct is no longer cut: the guards
  were accepted by replaying 41,441 saved model outputs, with 0 of 152
  hand-checked correct long pages aborted.
- Runaway cut in output tokens per tile bucket, from the longest outputs the
  model was trained on plus 10% (B0 6,500 / B1 25,500 / B2 29,500 / B3 26,500 /
  text 7,000), read from the token usage the model server reports on the
  stream. Without usage, a 60,000-character cap applies.
- Every abort records what fired, the score, the threshold and the last 2,000
  characters in `processing_log.pages[].trail[].abort_evidence`.
- A page is judged degenerate only when both the raw output and the output
  with markup stripped compress above the gate, so HTML tables do not trip it.
- `/health` adds `loop_guard_v05`, including which cut the streams actually
  got. `scripts/loopguard_replay.py` replays the guard over saved outputs.

**Known limits.**
- A model server that rejects `stream_options` with HTTP 400 fails pages until
  `SHREW_V05_STREAM_USAGE=0` is set. vLLM accepts the option.
- A text page that literally contains one of the model chat template's task
  tags (for example `<tables_otsl>`) is replaced by that task's prompt inside
  the template. The server counts it correctly and logs a warning.
- A loop that changes a number on every repeat can run to the output cut.

## v0.4.1 — 2026-10-25

Security release: dependency and base-image updates only. No code, API or
decode-recipe changes; `/v1/convert` output is unchanged (verified on PNG with
alpha + EXIF, LZW TIFF with alpha + EXIF, EXIF-rotated JPEG, palette PNG with
transparency, a 2-page PDF and a DOCX — byte-identical page images and
responses against v0.4.0).

**Python packages (image and `pip install`):**
- `pillow` 12.3.0 → **13.0.0** (41 advisories, 5 critical, 23 high). Pillow
  13.0.0 is the only release carrying these fixes. The package floor is now
  `Pillow>=13.0.0`; nothing shrew uses was removed or changed in 13.0.
- `certifi` 2026.7.22 → 2026.10.19 (1 critical)
- `filelock` 4.0.4 → 4.2.1 (1 high, 2 low)
- `setuptools` 84.0.0 → 84.1.0 (1 low)
- `pip` (image tooling) 25.0.1 → 26.2.2 (5 medium, 1 low; 26.2.2 also
  re-vendors a fixed certifi)

**Base image:** `python:3.12-slim` (Debian 13.6, Python 3.12.13) →
`python:3.12.15-slim-trixie` (Debian 13.7) plus `apt-get upgrade` at build
time. Clears 491 OS-package CVEs (4 critical, 94 high, 356 medium, 34 low,
3 unknown); every remaining Debian finding has no fix published yet.

**Reproducible image deps:** `docker/requirements.lock` pins every Python
package in the server image (installed as a pip constraints file), so a
rebuild no longer floats to whatever is newest on PyPI. Only the packages
above changed versus the v0.4.0 image.

**Known, not fixable by an upgrade yet:** pip 26.2.2 vendors `urllib3` 2.7.0
(2 high, 1 medium), `msgpack` 1.1.2 (1 high) and a `setuptools` 70.3.0 copy
(1 high, 1 medium, 1 low). These are pip's private copies, used only when
running `pip` inside the container; no pip release ships fixed versions yet.

| Image scan (trivy) | v0.4.0 | v0.4.1 |
|---|---|---|
| Python packages | 52 (6 critical, 24 high) | 7 pip-vendored (0 critical, 4 high) |
| Debian packages | 1002 (5 critical, 166 high), 491 fixable | 511 (1 critical, 72 high), 0 fixable |
| pip-audit / osv-scanner on installed packages | 41 / 46 advisory records | 0 / 0 |

### Python advisories fixed

| Package | v0.4.0 | v0.4.1 | CVE | GHSA | Severity |
|---|---|---|---|---|---|
| certifi | 2026.7.22 | 2026.10.19 | — | GHSA-6q48-6c7w-9gw2 | CRITICAL |
| filelock | 4.0.4 | 4.2.1 | CVE-2026-112940 | GHSA-v4x8-3wr5-3wq8 | HIGH |
| filelock | 4.0.4 | 4.2.1 | CVE-2026-112907 | GHSA-567q-5qvw-pf92 | LOW |
| filelock | 4.0.4 | 4.2.1 | CVE-2026-112913 | GHSA-9vhv-jxww-xfm5 | LOW |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112393 | GHSA-332p-7hrc-92wf | CRITICAL |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112398 | GHSA-5x8w-8jj5-q52h | CRITICAL |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112403 | GHSA-8g5g-8vmr-9782 | CRITICAL |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112900 | GHSA-w889-685w-c8fh | CRITICAL |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96639 | GHSA-v9pv-5gc8-w2m6 | CRITICAL |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112390 | GHSA-22hg-r758-rrw9 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112392 | GHSA-27h8-gf7j-v5hc | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112397 | GHSA-58r4-6rv3-gfh8 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112399 | GHSA-5xm2-6676-qcp9 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112400 | GHSA-65qm-jvmh-6pqg | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112402 | GHSA-7mwm-ghpf-9vrm | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112404 | GHSA-c6hw-5grf-ff96 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112405 | GHSA-cp9v-662q-vvx9 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112406 | GHSA-f2g6-542v-9j58 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112892 | GHSA-gg2r-wvfm-q9rx | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112893 | GHSA-j4m9-6w36-pw47 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112894 | GHSA-jg86-v3jv-hrpm | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112895 | GHSA-p4wg-p73j-c528 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112896 | GHSA-pchr-8j38-3x4p | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112897 | GHSA-q45j-58j2-45rg | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112902 | GHSA-xvh5-g6gv-559v | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96637 | GHSA-g842-9rc4-69pw | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96640 | GHSA-mrfp-p49p-3hf2 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96642 | GHSA-3j72-p6qg-6xp7 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96643 | GHSA-g4qv-2jxx-769h | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96644 | GHSA-9v9v-9qvf-h2hj | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96778 | GHSA-g7cr-3p24-7wf7 | HIGH |
| pillow | 12.3.0 | 13.0.0 | — | GHSA-78g4-xqwv-q3g8 | HIGH |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112391 | GHSA-254f-3936-288h | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112394 | GHSA-4558-3h8r-v8xp | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112395 | GHSA-462x-pgg6-55fp | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112396 | GHSA-4rr5-89j8-mwwm | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112401 | GHSA-74r2-7ff9-mjj2 | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112891 | GHSA-fc9g-5qg7-mf45 | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112898 | GHSA-rfgq-q3w2-pmv2 | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112899 | GHSA-vx6w-vv9f-6gvg | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-112901 | GHSA-xgh8-jp6q-p5x8 | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-114501 | GHSA-654x-cwwv-5j9c | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96636 | GHSA-p8hx-v2p6-rp84 | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96638 | GHSA-24rc-8hj2-v98c | MEDIUM |
| pillow | 12.3.0 | 13.0.0 | CVE-2026-96641 | GHSA-4rm8-3hmm-39fg | MEDIUM |
| pip | 25.0.1 | 26.2.0 | CVE-2025-8869 | — | MEDIUM |
| pip | 25.0.1 | 26.2.0 | CVE-2026-13346 | — | MEDIUM |
| pip | 25.0.1 | 26.2.0 | CVE-2026-3219 | — | MEDIUM |
| pip | 25.0.1 | 26.2.0 | CVE-2026-6357 | — | MEDIUM |
| pip | 25.0.1 | 26.2.0 | CVE-2026-8643 | — | MEDIUM |
| pip | 25.0.1 | 26.2.0 | CVE-2026-1703 | — | LOW |
| setuptools | 84.0.0 | 84.1.0 | — | GHSA-xmj3-9gf7-h52w | LOW |



## v0.4.0 — 2026-09-27

Ships alongside **shrew-ocr-preview v0.4**. shrew-server ≥ 0.4.0 is required to
serve v0.4 with its tested decode recipe; v0.3 models keep working (see
"Restoring the v0.3.x ladder" below).

**New default decode recipe (structured mode).** Two model attempts per page,
then the fallback client when one is configured:
- try 1 samples at temperature 0.4, presence penalty 0.3, with a seed derived
  from the page input (`SHREW_SEED_POLICY=fixed`, so reruns reproduce);
- on any failure (parse, schema, repetition abort) try 2 runs the same
  un-enforced contract at 0.4 / 0.3 with a fresh seed;
- no same-config re-roll; a page that fails both goes to the fallback model if
  `FALLBACK_VLM_URL` is set, and otherwise ships its page image as before.

New defaults: `SHREW_TRY1_TEMP=0.4`, `SHREW_TRY2_TEMP=0.4`,
`SHREW_RETRY_PP=0.3`, `SHREW_TRY2_ENFORCE=0`, `SHREW_ABORT_REROLL=0`
(`SHREW_TRY1_PP=0.3` and `SHREW_SEED_POLICY=fixed` unchanged). Every
environment variable and every per-request override (`temperature`,
`retry_temperature`, `seed_policy`, `retry_enforce`) still works.

Measured on a document-retrieval benchmark, same server build for every arm:
shrew-ocr-preview v0.4 with this recipe reaches hit@5 0.908 vs 0.884 for v0.3
at its shipped defaults, with no regression on any query type and failed
pages 0.32 % vs 1.00 %.

**Restoring the v0.3.x ladder** (greedy first pass, one re-roll on a loop,
greedy enforced retry at presence penalty 0.6):

    SHREW_TRY1_TEMP=0 SHREW_TRY2_TEMP=0 SHREW_TRY2_ENFORCE=1 SHREW_ABORT_REROLL=1 SHREW_RETRY_PP=0.6

**Decode fields in the response.** `processing_log.decode` records the whole
recipe (both temperatures, seed policy, both presence penalties, whether the
retry was enforced) plus per-document `rescued_by` counts, an `attempts`
histogram and total `model_calls`. Each page records `rescued_by` (`none`,
`reroll`, `retry_enforced`, `retry_unenforced`, `fallback`) and `model_calls`.

**Also in this release.**
- Stop-at-JSON-close guard: if the model keeps generating after the top-level
  JSON object has closed, the stream is stopped, the text is trimmed at the
  closing brace and the page records `finish_reason` `json_close`; the gates
  report `json_close_stops` (normally 0). `SHREW_JSON_CLOSE_GUARD=0` disables it.
- Bounded document summary (`SHREW_DOC_SUMMARY_MAX_CHARS`, default 4000) with
  selectable modes (`SHREW_DOC_SUMMARY_MODE`: `deterministic`, `contract_sos`,
  …) and per-request `summary_mode` / `summary_max_chars`.
- Guard warnings are prefixed with the document id and page.
