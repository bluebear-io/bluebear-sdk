# Contributing to the Bluebear SDK

## Before You Start

- For bugs, feature requests, and design discussions, prefer opening a GitHub issue first unless you already have maintainer guidance.
- Keep pull requests scoped to one logical change.
- For sensitive security issues, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Commit Convention

Semantic commits are recommended:

```
<type>(<scope>): <subject>

<body>

<footer>
```

### Types

- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Code style changes (formatting, no logic change)
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `test`: Adding or updating tests
- `chore`: Maintenance tasks
- `ci`: CI/CD changes

### Examples

```bash
feat(python): report model turns that fail

fix(ts): keep the original error when a tool throws

docs: explain how to generate the types

chore(deps): bump typescript from 6.0.2 to 6.0.3
```

### Footers

```bash
# Reference GitHub issues
Refs: #123

# Breaking changes
BREAKING CHANGE: `result` takes the error as its second argument

# Co-authored commits
Co-Authored-By: Claude <noreply@anthropic.com>
```

## Development Workflow

1. Create or identify the GitHub issue for the change when appropriate.
2. Create a descriptive branch such as `feat/tool-results` or `fix/session-end`.
3. Make the smallest change that fully addresses the problem.
4. Add or update tests when behavior changes.
5. Run the relevant checks locally before opening a PR.
6. Open a pull request with context, risk notes, and any follow-up work.

## Pull Requests

- Write the title as a semantic commit. The changelog and the next version come from it; mark a breaking change with `!`, for example `feat(ts)!: rename result`.
- Link the related issue when one exists, for example `Closes #123`.
- Include test coverage notes or explain why tests were not added.
- Ensure CI passes before requesting review.
- Address review comments explicitly in follow-up commits or replies.

## Questions?

- Open a GitHub issue for product or implementation questions.
