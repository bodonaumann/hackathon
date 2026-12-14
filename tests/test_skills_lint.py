from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent.parent / ".claude" / "skills"


def test_all_skills_have_valid_frontmatter() -> None:
    skill_files = sorted(SKILLS_DIR.glob("*/SKILL.md"))
    assert len(skill_files) >= 6
    for path in skill_files:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{path} missing YAML frontmatter"
        header = text.split("---\n", 2)[1]
        lines = dict(
            line.split(":", 1) for line in header.strip().splitlines() if ":" in line
        )
        assert lines.get("name", "").strip() == path.parent.name
        assert len(lines.get("description", "").strip()) > 20
