param($src, $pdf)
$w = New-Object -ComObject Word.Application
$w.Visible = $false; $w.DisplayAlerts = 0
$d = $w.Documents.Open($src, $false, $false, $false)
$d.TablesOfContents(1).Update()
$d.Save()
$d.ExportAsFixedFormat($pdf, 17)
"pages: " + $d.ComputeStatistics(2)
$d.Close(0); $w.Quit()
