"""run any script with notebooks: python tmp/withbooks.py SCRIPT ARGS..   (BOOKS=1 : as ever, through the same code)"""
import sys, runpy; sys.path[:0]=['fast9','.','gates','body','tmp']; a=sys.argv[1:]; sys.argv=['x','-']
import plain_5 as J, books; books.use(J); sys.argv=a; runpy.run_path(a[0],run_name='__main__')
