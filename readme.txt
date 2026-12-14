Here are the steps for VS Code on Windows. The same commands work on macOS or Linux with a few small changes, noted below.

1. Open the project
Unzip policy_rag.zip, then in VS Code choose File → Open Folder and pick the policy_rag folder. It must be the folder that contains pyproject.toml, because the commands use relative paths like sample_docs.

2. Open a terminal
Press Ctrl+to open the integrated terminal, and check that it's in thepolicy_rag` folder.

3. Create and activate a virtual environment

powershell
python -m venv venv
venv\Scripts\Activate.ps1

If PowerShell blocks the script, run Set-ExecutionPolicy -Scope CurrentUser RemoteSigned once, then try again. On macOS or Linux, use source venv/bin/activate. When VS Code asks, or via Ctrl+Shift+P → "Python: Select Interpreter", pick the venv one.

4. Install the project

powershell
pip install -e ".[dev]"

This installs the policyrag command and pytest. The offline mode needs nothing else.

5. Run it

powershell
policyrag ask "How many days of annual leave do I get?"
policyrag ask "What is the hotel limit per night?"
policyrag eval
pytest

ask prints an answer with [1]-style citations and the source file. eval prints hit@3 and MRR. It will show one MISS (the "lose my laptop" question), which is expected.

6. Optional: use Claude for the answers

powershell
pip install -e ".[llm]"
$env:ANTHROPIC_API_KEY = "your-key-here"
policyrag ask --llm "Can I share a Confidential file with a vendor?"

In PowerShell the key lasts only for that terminal window. Use export ANTHROPIC_API_KEY=... on macOS or Linux. The README says set, which only works in the old Command Prompt (cmd), not in VS Code's default PowerShell. Never commit the key to GitHub.

7. Use your own documents
Put .md or .txt files in a folder, with # headings for sections, and run:

powershell
policyrag --docs C:\path\to\yourfolder ask "your question"

Note that --docs goes before ask. To measure quality on your documents, copy eval/questions.jsonl, write your own questions with the file each answer should come from, and run policyrag --docs yourfolder eval --questions yourquestions.jsonl.

For the Career Copilot, do the same steps in its own folder, but install with pip install -r requirements.txt and start it with python app.py. Then open http://127.0.0.1:5000. Use a separate venv for each project so their packages stay apart.

If a step fails, send me the exact error message and I'll sort it out. A common one is policyrag not being recognized, which means the venv isn't active. Run python -m policyrag ask "..." instead.