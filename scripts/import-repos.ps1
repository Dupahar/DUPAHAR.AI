$ErrorActionPreference = 'Stop'

# Imports the three existing repositories into this monorepo using git subtree.
# Preserves commit history under component prefixes.

$repos = @(
    @{ Name = 'geo-ai'; Url = 'https://github.com/Dupahar/GEO-AI-Feature-Extraction.git'; Prefix = 'components/geo-ai-feature-extraction' },
    @{ Name = 'eco-hydro'; Url = 'https://github.com/Dupahar/Eco-Hydro-AI.git'; Prefix = 'components/eco-hydro-ai' },
    @{ Name = 'terra-ai'; Url = 'https://github.com/Dupahar/TERRA.AI.git'; Prefix = 'components/terra-ai' }
)

function Get-DefaultBranch([string]$remoteName) {
    $symbolicRef = git symbolic-ref "refs/remotes/$remoteName/HEAD" 2>$null
    if ($LASTEXITCODE -eq 0 -and $symbolicRef) {
        return ($symbolicRef -replace "refs/remotes/$remoteName/", '')
    }
    return 'main'
}

foreach ($repo in $repos) {
    Write-Host "\n==> Processing $($repo.Name)" -ForegroundColor Cyan

    $existingRemote = git remote | Where-Object { $_ -eq $repo.Name }
    if (-not $existingRemote) {
        git remote add $repo.Name $repo.Url
    }

    git fetch $repo.Name

    $branch = Get-DefaultBranch -remoteName $repo.Name
    Write-Host "Using branch: $branch" -ForegroundColor Yellow

    if (Test-Path $repo.Prefix) {
        Write-Host "Skipping add; prefix already exists: $($repo.Prefix)" -ForegroundColor DarkYellow
        continue
    }

    git subtree add --prefix=$($repo.Prefix) $($repo.Name) $branch
}

Write-Host "\nImport complete." -ForegroundColor Green
Write-Host "Review with: git log --oneline --graph --decorate --all" -ForegroundColor Green
